# PubMed & PMC Author Email Finder (Streamlit Web App)

A lightweight Streamlit web application that queries **PubMed (`db="pubmed"`)** and **PubMed Central (`db="pmc"`)** via NCBI E-utilities (`Bio.Entrez`) to find verified correspondence email addresses for a target author.

## Features
- **Dual Database Coverage**: Searches both subscription journals in PubMed (`<AffiliationInfo>`) and open-access full-text articles in PMC (`<corresp>` and `<aff>`).
- **Thread-Safe Rate Limiting & Retries**: Automatically enforces NCBI's E-utilities rate limits (2.5 req/sec without an API key, 8.5 req/sec with an API key) across concurrent sessions with exponential backoff on HTTP 429 errors.
- **Deduplication & CSV Export**: Merges matching records across PubMed and PMC and provides one-click CSV download.

---

## Files Included
- `app.py` — Main Streamlit web application with rate-limit protection and `st.secrets` support.
- `requirements.txt` — Python dependencies.
- `secrets.toml.example` — Template for configuring `NCBI_EMAIL` and `NCBI_API_KEY`.
- `.gitignore` — Ensures `.streamlit/secrets.toml` is never committed to GitHub.

---

## Local Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.streamlit` folder and copy `secrets.toml.example` to `.streamlit/secrets.toml`:
   ```bash
   mkdir -p .streamlit
   cp secrets.toml.example .streamlit/secrets.toml
   ```
3. Edit `.streamlit/secrets.toml` with your email (and optional free NCBI API key), then run:
   ```bash
   streamlit run app.py
   ```

---

## Free Deployment on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `.gitignore`, and `README.md` to a **GitHub** repository (do **not** commit `.streamlit/secrets.toml`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch, and set **Main file path** to `app.py`.
4. Click **Advanced settings...** -> **Secrets** and paste:
   ```toml
   NCBI_EMAIL = "your_email@example.com"
   NCBI_API_KEY = "your_optional_ncbi_api_key"
   ```
5. Click **Deploy!**
