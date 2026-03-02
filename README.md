# makeCV

A Streamlit web application that tailors your CV and generates cover letters for specific job applications using OpenAI.

## Features

- **JD-based CV Tailoring** - Paste or upload a job description, and the app will customize your existing LaTeX CV to highlight relevant skills and experience
- **Cover Letter Generation** - Automatically generates a tailored LaTeX cover letter aligned with the job description
- **PDF Compilation** - Renders the tailored CV and cover letter to downloadable PDF files
- **Application Question Helper** - Helps answer custom job application questions based on your CV and the job description

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up environment variables:
```bash
export OPENAI_API_KEY=your_api_key_here
```

3. Ensure you have LaTeX installed with `pdflatex` in your PATH

## Usage

1. Place your base CV in the `cv/` directory as `main.tex`
2. Place your cover letter template in the `cv/` directory as `cover_letter.tex`
3. Run the application:
```bash
streamlit run app.py
```

4. In the web interface:
   - Configure the CV folder path and filename in the sidebar
   - Paste or upload a job description
   - Click "Generate" to create tailored CV and cover letter LaTeX
   - Click "Render PDFs from current LaTeX" to compile PDFs
   - Download the PDFs using the provided buttons

5. Use the "Application Question Helper" section to generate answers for written application questions

## Requirements

- Python 3.8+
- Streamlit
- OpenAI Python SDK
- LaTeX distribution (with pdflatex)
