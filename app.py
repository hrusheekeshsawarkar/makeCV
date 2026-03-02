import os
import logging
from pathlib import Path

import streamlit as st
from openai import OpenAI
import subprocess
import tempfile
import shutil
from dotenv import load_dotenv


# ---------- Setup ----------
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("makeCV")


def get_openai_client() -> OpenAI:
    """
    Create an OpenAI client using the official pattern:
    - API key is read from the OPENAI_API_KEY env var, as per docs.
    See: https://developers.openai.com/api/reference/overview
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY is not set in the environment.")
        raise RuntimeError(
            "OPENAI_API_KEY environment variable is not set. "
            "Please export it before running the app."
        )

    logger.info("Initializing OpenAI client.")
    # The SDK reads the key from the environment; we don't pass extra kwargs.
    client = OpenAI()
    logger.info("OpenAI client initialized successfully.")
    return client


def load_text_file(path: Path | None) -> str | None:
    if not path:
        return None
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def extract_jd_text(uploaded_file, pasted_text: str) -> str:
    if pasted_text.strip():
        return pasted_text.strip()
    if uploaded_file is not None:
        # For now assume text-based upload; you can extend to PDF parsing later.
        return uploaded_file.read().decode("utf-8", errors="ignore")
    return ""


def call_openai_for_latex(
    client: OpenAI, jd_text: str, cv_latex: str, cover_letter_template: str | None
) -> tuple[str, str, int | None, int | None]:
    """
    Use the OpenAI model to:
    - Extract key skills/keywords from JD
    - Modify the LaTeX CV content (keeping structure similar)
    - Generate a LaTeX cover letter
    Returns: (tailored_cv_latex, cover_letter_latex)
    """
    logger.info(
        "Preparing OpenAI request for LaTeX generation. JD length=%d chars, CV length=%d chars",
        len(jd_text or ""),
        len(cv_latex or ""),
    )

    # Use plain-text delimiters instead of JSON to avoid escaping issues with LaTeX backslashes.
    system_prompt = (
        "You are an expert career coach and LaTeX resume writer. "
        "Given a job description and an existing LaTeX CV, you will:\n"
        "1) Extract the most relevant skills, responsibilities, and keywords.\n"
        "2) Carefully tailor the CV content to the job while preserving the original LaTeX structure "
        "   as much as reasonably possible (sections, overall layout, macros).\n"
        "   - You may add, remove, or rewrite bullet points.\n"
        "   - Keep it concise, impactful, human and ATS friendly.\n"
        "3) Generate a separate LaTeX cover letter that aligns the candidate's experience with the JD.\n\n"
        "Very important LaTeX rules (to avoid compile errors):\n"
        "- PRESERVE all LaTeX comments (lines starting with %). Do NOT escape the % in comments.\n"
        "- Do NOT modify the definitions of custom commands like \\resumeItem, \\resumeSubheading, "
        "\\resumeItemListStart, or \\resumeItemListEnd.\n"
        "- When editing bullets, only change the TEXT inside { ... } of existing \\resumeItem commands, "
        "or duplicate / delete entire \\resumeItem lines.\n"
        "- Never cut a \\resumeItem line in half or nest one \\resumeItem inside another.\n"
        "- Always keep list environments balanced: every \\resumeItemListStart must have a matching "
        "\\resumeItemListEnd, and every \\begin{itemize} must have a matching \\end{itemize}.\n"
        "- In regular text content (not comments), always escape percent signs as \\% (never use a bare % in text).\n"
        "Cover letter formatting:\n"
        "- You are given an existing LaTeX cover letter template below. Preserve its preamble, fonts, spacing, and layout style.\n"
        "- You may update the date, company name, role title, and body text, but keep the overall structure and formatting.\n"
        "- Write in a natural, conversational tone—avoid overly formal or AI-generated-sounding phrases.\n"
        "- Keep the letter concise and ensure it fits on ONE page. Use tight, impactful sentences.\n"
        "- NEVER use em dashes (—). Use regular hyphens (-), commas, or periods instead.\n"
        "- Write as if a real person wrote it—avoid clichés, excessive enthusiasm, or robotic transitions.\n\n"
        "Important formatting rules:\n"
        "- DO NOT return JSON.\n"
        "- DO NOT wrap the output in markdown code fences.\n"
        "- Output plain text using exactly the following delimiters:\n"
        "  ===TAILORED_CV_BEGIN===\n"
        "  <FULL_LATEX_FOR_CV>\n"
        "  ===TAILORED_CV_END===\n"
        "  ===COVER_LETTER_BEGIN===\n"
        "  <FULL_LATEX_FOR_COVER_LETTER>\n"
        "  ===COVER_LETTER_END===\n"
        "Ensure both LaTeX documents are compilable and self-contained."
    )

    user_prompt = (
        "JOB_DESCRIPTION:\n"
        "----------------\n"
        f"{jd_text}\n\n"
        "CURRENT_CV_LATEX:\n"
        "-----------------\n"
        f"{cv_latex}\n"
        "\n"
        "COVER_LETTER_TEMPLATE_LATEX:\n"
        "----------------------------\n"
        f"{cover_letter_template or ''}\n"
    )

    # Use responses.create. We'll parse the output using custom delimiters.
    logger.info("Calling OpenAI Responses API (model=gpt-5-nano-2025-08-07).")
    response = client.responses.create(
        model="gpt-5-mini-2025-08-07",
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    logger.info("Received response from OpenAI.")

    # Be defensive about the Responses API structure to avoid 'NoneType' errors.
    content: str | None = None
    try:
        if getattr(response, "output", None):
            first_item = response.output[0]
            if getattr(first_item, "content", None):
                first_content = first_item.content[0]
                text_attr = getattr(first_content, "text", None)
                if isinstance(text_attr, str) and text_attr.strip():
                    content = text_attr
        if (not content or not content.strip()) and hasattr(response, "output_text"):
            ot = getattr(response, "output_text")
            if isinstance(ot, str) and ot.strip():
                content = ot
    except Exception as e:  # noqa: BLE001
        logger.exception("Unexpected structure when reading Responses API output: %s", e)

    if not content:
        logger.error("No text content found in Responses API response: %r", response)
        raise ValueError("No text output returned from OpenAI Responses API.")
    logger.info("Parsing OpenAI response using custom delimiters.")

    def extract_between(text: str, start: str, end: str) -> str | None:
        s = text.find(start)
        if s == -1:
            return None
        s += len(start)
        e = text.find(end, s)
        if e == -1:
            return None
        return text[s:e].strip()

    cv_latex_out = extract_between(
        content, "===TAILORED_CV_BEGIN===", "===TAILORED_CV_END==="
    )

    # Be tolerant to small variations in the cover letter delimiters.
    cl_latex_out = extract_between(
        content, "===COVER_LETTER_BEGIN===", "===COVER_LETTER_END==="
    )
    if cl_latex_out is None:
        # Some model runs may accidentally use ***COVER_LETTER_END*** instead.
        cl_latex_out = extract_between(
            content, "===COVER_LETTER_BEGIN===", "***COVER_LETTER_END***"
        )
    if cl_latex_out is None:
        # Final fallback: look for bare tokens without surrounding symbols.
        cl_latex_out = extract_between(
            content, "COVER_LETTER_BEGIN", "COVER_LETTER_END"
        )

    if cv_latex_out is None or cl_latex_out is None:
        logger.error(
            "Failed to parse LaTeX blocks from OpenAI response. Raw content:\n%s",
            content,
        )
        raise ValueError("Could not parse LaTeX blocks from OpenAI response.")

    # Post-process LaTeX: remove em dashes and fix unescaped percent signs.
    import re as _re  # local import to avoid top-level dependency if unused

    def _fix_percent(text: str) -> str:
        """
        Replace bare % with \% in text content, but preserve LaTeX comments.
        LaTeX comments start with % at the beginning of a line (after optional whitespace).
        """
        lines = text.split("\n")
        fixed_lines = []
        for line in lines:
            # Check if this line is a LaTeX comment (starts with % after optional whitespace)
            stripped = line.lstrip()
            if stripped.startswith("%"):
                # This is a comment line - leave it as-is
                fixed_lines.append(line)
            else:
                # This is regular text - escape unescaped % signs
                # Replace % that are not already escaped and not part of \%
                fixed_line = _re.sub(r"(?<!\\)%(?!\s*$)", r"\\%", line)
                fixed_lines.append(fixed_line)
        return "\n".join(fixed_lines)

    if cv_latex_out:
        cv_latex_out = _fix_percent(cv_latex_out)
        logger.info("Post-processed CV LaTeX: fixed percent signs (preserved comments).")

    # Post-process cover letter: remove em dashes and ensure natural tone
    if cl_latex_out:
        # Replace em dashes (—) with regular hyphens or commas
        cl_latex_out = cl_latex_out.replace("—", "-").replace("–", "-")  # em dash and en dash
        cl_latex_out = _fix_percent(cl_latex_out)
        logger.info("Post-processed cover letter: removed em dashes and fixed percent signs.")

    # Token usage (may not always be present depending on API configuration).
    input_tokens: int | None = None
    output_tokens: int | None = None
    usage = getattr(response, "usage", None)
    if usage is not None:
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        logger.info(
            "Token usage - input: %s, output: %s", str(input_tokens), str(output_tokens)
        )

    logger.info("Successfully parsed tailored CV and cover letter LaTeX from response.")
    return cv_latex_out, cl_latex_out, input_tokens, output_tokens


def call_openai_for_question(
    client: OpenAI,
    jd_text: str,
    cv_latex: str,
    question: str,
) -> tuple[str, int | None, int | None]:
    """
    Use the OpenAI model to answer a custom application question
    grounded in the job description and the candidate's CV.
    """
    logger.info(
        "Preparing OpenAI request for application question. JD length=%d chars, CV length=%d chars, question length=%d chars",
        len(jd_text or ""),
        len(cv_latex or ""),
        len(question or ""),
    )

    system_prompt = (
        "You are helping a candidate answer written questions in a job application.\n"
        "Use ONLY the information from the provided job description and CV. "
        "If something is not mentioned, do not invent details—stay honest and grounded.\n\n"
        "Writing style requirements:\n"
        "- Clear, natural, and human; avoid generic AI-sounding phrases.\n"
        "- Focus on specific experiences, skills, and impact from the CV that match the JD.\n"
        "- Keep answers concise and typically under 200–250 words unless the question clearly requires more.\n"
        "- Do not use em dashes (—) or en dashes (–); use regular hyphens (-), commas, or periods instead.\n"
    )

    user_prompt = (
        "JOB_DESCRIPTION:\n"
        "----------------\n"
        f"{jd_text}\n\n"
        "CANDIDATE_CV_LATEX:\n"
        "-------------------\n"
        f"{cv_latex}\n\n"
        "APPLICATION_QUESTION:\n"
        "---------------------\n"
        f"{question}\n"
    )

    logger.info("Calling OpenAI Responses API for application question (model=gpt-5-nano-2025-08-07).")
    response = client.responses.create(
        model="gpt-5-nano-2025-08-07",
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    logger.info("Received response from OpenAI for application question.")

    content: str | None = None
    try:
        if getattr(response, "output", None):
            first_item = response.output[0]
            if getattr(first_item, "content", None):
                first_content = first_item.content[0]
                text_attr = getattr(first_content, "text", None)
                if isinstance(text_attr, str) and text_attr.strip():
                    content = text_attr
        if (not content or not content.strip()) and hasattr(response, "output_text"):
            ot = getattr(response, "output_text")
            if isinstance(ot, str) and ot.strip():
                content = ot
    except Exception as e:  # noqa: BLE001
        logger.exception(
            "Unexpected structure when reading Responses API output for question: %s",
            e,
        )

    if not content:
        logger.error("No text content found in Responses API response for question: %r", response)
        raise ValueError("No text output returned from OpenAI for application question.")

    # Strip any leading/trailing whitespace and ensure no em/en dashes.
    answer_text = content.strip().replace("—", "-").replace("–", "-")

    input_tokens: int | None = None
    output_tokens: int | None = None
    usage = getattr(response, "usage", None)
    if usage is not None:
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        logger.info(
            "Question token usage - input: %s, output: %s",
            str(input_tokens),
            str(output_tokens),
        )

    return answer_text, input_tokens, output_tokens


def compile_latex_to_pdf(latex_source: str, asset_dir: Path | None = None) -> bytes | None:
    """
    Compile LaTeX source string to PDF bytes using `pdflatex`.
    Requires a LaTeX distribution with `pdflatex` installed on your system.
    Returns PDF bytes on success, or None on failure.
    """
    logger.info("Starting LaTeX compilation to PDF.")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        tex_path = tmp_path / "document.tex"
        pdf_path = tmp_path / "document.pdf"

        tex_path.write_text(latex_source, encoding="utf-8")
        logger.info("Written LaTeX source to temporary file: %s", tex_path)

        # If an asset directory is provided (e.g. where profile_pic2.png lives), copy its files.
        if asset_dir and asset_dir.exists():
            try:
                for item in asset_dir.iterdir():
                    # Copy only files (not directories) into the temp dir.
                    if item.is_file():
                        shutil.copy(item, tmp_path / item.name)
                logger.info("Copied assets from %s into temporary directory.", asset_dir)
            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to copy some assets from %s: %s", asset_dir, e)

        try:
            # Run pdflatex twice to resolve references; suppress stdout in Streamlit.
            for _ in range(2):
                result = subprocess.run(
                    ["pdflatex", "-interaction=nonstopmode", tex_path.name],
                    cwd=tmpdir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                if result.returncode != 0:
                    # pdflatex sometimes returns non-zero even when a PDF is written;
                    # treat this as a warning and continue, we'll check for the PDF afterwards.
                    logger.warning(
                        "pdflatex returned non-zero exit code %d. Output:\n%s",
                        result.returncode,
                        result.stdout.decode("utf-8", errors="ignore"),
                    )
                else:
                    logger.info("pdflatex run completed successfully with return code 0.")

            if not pdf_path.exists():
                logger.error("Expected PDF output not found at: %s", pdf_path)
                return None

            pdf_bytes = pdf_path.read_bytes()
            logger.info("Successfully compiled LaTeX to PDF (%d bytes).", len(pdf_bytes))
            return pdf_bytes
        except FileNotFoundError:
            # pdflatex not installed / not in PATH
            logger.exception(
                "pdflatex command not found. Please ensure LaTeX is installed and in PATH."
            )
            return None


def main() -> None:
    st.set_page_config(page_title="JD-based CV & Cover Letter Generator", layout="wide")
    st.title("JD-based CV & Cover Letter Generator")

    st.sidebar.header("Configuration")
    base_cv_dir = st.sidebar.text_input(
        "Base CV folder path",
        value=str(Path.cwd() / "cv"),
        help="Place your default LaTeX CV here (e.g. main.tex).",
    )
    base_cv_filename = st.sidebar.text_input(
        "Base CV file name",
        value="main.tex",
        help="Name of your LaTeX CV file inside the folder.",
    )

    cv_path = Path(base_cv_dir).joinpath(base_cv_filename)
    base_cv_latex = load_text_file(cv_path)

    cover_letter_template_path = Path(base_cv_dir).joinpath("cover_letter.tex")
    cover_letter_template = load_text_file(cover_letter_template_path)

    st.sidebar.markdown(
        f"**Loaded CV:** `{cv_path.name}` - "
        f"{'OK' if base_cv_latex else 'Missing or unreadable'}"
    )
    st.sidebar.markdown(
        f"**Cover Letter Template:** `cover_letter.tex` - "
        f"{'OK' if cover_letter_template else 'Missing or unreadable'}"
    )

    st.header("1. Job Description")
    jd_col1, jd_col2 = st.columns(2)
    with jd_col1:
        pasted_jd = st.text_area(
            "Paste Job Description",
            height=260,
            placeholder="Paste the job description text here...",
        )
    with jd_col2:
        uploaded_jd = st.file_uploader(
            "Or upload JD as a text file (.txt)",
            type=["txt"],
        )

    jd_text = extract_jd_text(uploaded_jd, pasted_jd)

    st.header("2. Generate Tailored CV & Cover Letter")

    # Initialise session state for generated artifacts and usage.
    if "tailored_cv_latex" not in st.session_state:
        st.session_state["tailored_cv_latex"] = ""
    if "cover_letter_latex" not in st.session_state:
        st.session_state["cover_letter_latex"] = ""
    if "token_usage" not in st.session_state:
        st.session_state["token_usage"] = None
    if "company_name" not in st.session_state:
        st.session_state["company_name"] = ""
    if "qa_history" not in st.session_state:
        # Each item: {"question": str, "answer": str, "input_tokens": int|None, "output_tokens": int|None}
        st.session_state["qa_history"] = []
    if "cv_pdf_bytes" not in st.session_state:
        st.session_state["cv_pdf_bytes"] = None
    if "cl_pdf_bytes" not in st.session_state:
        st.session_state["cl_pdf_bytes"] = None

    col_actions = st.columns(3)
    with col_actions[0]:
        st.session_state["company_name"] = st.text_input(
            "Company name (used in file names)",
            value=st.session_state["company_name"],
            placeholder="e.g. Cloover",
        )
    with col_actions[1]:
        generate_clicked = st.button("Generate", type="primary")
    with col_actions[2]:
        reset_clicked = st.button("Reset", type="secondary")

    if reset_clicked:
        st.session_state["tailored_cv_latex"] = ""
        st.session_state["cover_letter_latex"] = ""
        st.session_state["token_usage"] = None
        st.info("State reset. You can enter a new JD and generate again.")

    if generate_clicked:
        if not jd_text.strip():
            st.error("Please provide a job description (paste text or upload a file).")
            return
        if not base_cv_latex:
            st.error(
                "Base CV LaTeX not found. Please check the folder path and filename."
            )
            return

        with st.spinner("Calling OpenAI to generate tailored LaTeX..."):
            try:
                client = get_openai_client()
                (
                    tailored_cv_latex,
                    cover_letter_latex,
                    input_tokens,
                    output_tokens,
                ) = call_openai_for_latex(
                    client, jd_text, base_cv_latex, cover_letter_template
                )
            except Exception as e:
                st.error(f"Error while calling OpenAI: {e}")
                return

        st.session_state["tailored_cv_latex"] = tailored_cv_latex
        st.session_state["cover_letter_latex"] = cover_letter_latex
        st.session_state["token_usage"] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    if st.session_state["tailored_cv_latex"] or st.session_state["cover_letter_latex"]:
        st.success("LaTeX generated. You can review, edit, and download below.")

        # Show token usage if available.
        if st.session_state["token_usage"]:
            usage = st.session_state["token_usage"]
            st.markdown(
                f"**Token usage** – input: `{usage.get('input_tokens', 'N/A')}`, "
                f"output: `{usage.get('output_tokens', 'N/A')}`"
            )

        st.subheader("Tailored CV (LaTeX)")
        tailored_cv_text = st.text_area(
            "Tailored CV LaTeX",
            value=st.session_state["tailored_cv_latex"],
            height=300,
            key="tailored_cv_latex",
        )

        st.subheader("Cover Letter (LaTeX)")
        cover_letter_text = st.text_area(
            "Cover Letter LaTeX",
            value=st.session_state["cover_letter_latex"],
            height=300,
            key="cover_letter_latex",
        )

        # Manual render button to compile the current LaTeX into PDFs.
        if st.button("Render PDFs from current LaTeX", key="render_pdfs_btn"):
            # For the CV, pass the directory of the base CV so assets like profile pictures are available.
            cv_asset_dir = cv_path.parent if cv_path.exists() else None
            cv_pdf = compile_latex_to_pdf(tailored_cv_text, asset_dir=cv_asset_dir)
            cl_pdf = compile_latex_to_pdf(cover_letter_text, asset_dir=cv_asset_dir)

            st.session_state["cv_pdf_bytes"] = cv_pdf
            st.session_state["cl_pdf_bytes"] = cl_pdf

            if cv_pdf:
                st.success("CV LaTeX compiled to PDF successfully.")
            else:
                st.warning(
                    "CV LaTeX did not compile to PDF. Please check the LaTeX above "
                    "for syntax issues (e.g., unescaped %, mismatched braces, or "
                    "broken \\resumeItem commands)."
                )
            if cl_pdf:
                st.success("Cover letter LaTeX compiled to PDF successfully.")
            else:
                st.warning(
                    "Cover letter LaTeX did not compile to PDF. Please check the LaTeX above."
                )

        cv_pdf_bytes = st.session_state.get("cv_pdf_bytes")
        cl_pdf_bytes = st.session_state.get("cl_pdf_bytes")

        # Build safe filenames based on the company name (fallback if empty).
        company_raw = st.session_state.get("company_name", "").strip()
        if company_raw:
            import re as _re

            safe_company = _re.sub(r"[^A-Za-z0-9_-]+", "_", company_raw)
        else:
            safe_company = "company"

        cv_filename = f"{safe_company}_CV.pdf"
        cl_filename = f"{safe_company}_CL.pdf"

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            if cv_pdf_bytes:
                st.download_button(
                    "Download Tailored CV (PDF)",
                    data=cv_pdf_bytes,
                    file_name=cv_filename,
                    mime="application/pdf",
                )
            else:
                st.info(
                    "No compiled CV PDF available yet. "
                    "Click 'Render PDFs from current LaTeX' after fixing any LaTeX issues."
                )
        with col_dl2:
            if cl_pdf_bytes:
                st.download_button(
                    "Download Cover Letter (PDF)",
                    data=cl_pdf_bytes,
                    file_name=cl_filename,
                    mime="application/pdf",
                )
            else:
                st.info(
                    "No compiled cover letter PDF available yet. "
                    "Click 'Render PDFs from current LaTeX' after fixing any LaTeX issues."
                )

    # --- Section 3: Application Question Helper ---
    st.header("3. Application Question Helper")
    st.markdown(
        "Use this section to paste application questions (e.g., "
        "_Why do you want to work here?_). "
        "Answers are generated from the JD and your CV. You can ask multiple "
        "questions one by one; previous Q&A will stay listed below."
    )

    question_text = st.text_area(
        "Application question",
        key="application_question",
        placeholder="Paste a question from the application form here...",
        height=120,
    )

    q_col1, q_col2 = st.columns([1, 2])
    with q_col1:
        generate_q_clicked = st.button("Generate answer", key="generate_answer_btn")
    with q_col2:
        if st.session_state["qa_history"]:
            if st.button("Clear question history", key="clear_qa_history_btn"):
                st.session_state["qa_history"] = []
                st.info("Cleared question & answer history.")

    if generate_q_clicked:
        if not jd_text.strip():
            st.error("Please provide a job description before generating an answer.")
        elif not base_cv_latex:
            st.error(
                "Base CV LaTeX not found. Please check the folder path and filename."
            )
        elif not question_text.strip():
            st.error("Please paste a question before generating an answer.")
        else:
            with st.spinner("Generating answer based on your CV and the JD..."):
                try:
                    client = get_openai_client()
                    answer, q_in_tokens, q_out_tokens = call_openai_for_question(
                        client, jd_text, base_cv_latex, question_text
                    )
                except Exception as e:  # noqa: BLE001
                    st.error(f"Error while calling OpenAI for question: {e}")
                else:
                    st.session_state["qa_history"].append(
                        {
                            "question": question_text.strip(),
                            "answer": answer,
                            "input_tokens": q_in_tokens,
                            "output_tokens": q_out_tokens,
                        }
                    )

    if st.session_state["qa_history"]:
        st.subheader("Previous questions and answers")
        for idx, item in enumerate(st.session_state["qa_history"], start=1):
            with st.expander(f"Q{idx}: {item['question'][:80]}{'...' if len(item['question']) > 80 else ''}", expanded=False):
                st.markdown(f"**Question**:\n\n{item['question']}")
                st.markdown(f"**Answer**:\n\n{item['answer']}")
                if item.get("input_tokens") is not None or item.get("output_tokens") is not None:
                    st.caption(
                        f"Token usage – input: {item.get('input_tokens', 'N/A')}, "
                        f"output: {item.get('output_tokens', 'N/A')}"
                    )


if __name__ == "__main__":
    main()

