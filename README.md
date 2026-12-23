# RAG Agent System

## Overview

This repository contains an AI assistant built with a Retrieval-Augmented Generation (RAG) architecture. It can be deployed on Streamlit Cloud.

## Prerequisites

- Python 3.12
- GitHub account
- Streamlit Cloud account

## Clone the Repository

```bash
git clone https://github.com/shikharrathi/rag-agent-system.git
cd rag-agent-system
```

## Set Up the Environment

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows use .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Configure Secrets on Streamlit Cloud

1. Go to your Streamlit Cloud dashboard.
2. Click on **Secrets** for the app.
3. Add the following secrets (replace the placeholder values with your actual keys):

```
GROQ_API_KEY="your_groq_api_key"
ADMIN_PASSWORD="your_admin_password"
GITHUB_TOKEN="your_github_token"
```

> **Important:** Do not commit these secrets to the repository.

## Deploy to Streamlit Cloud

1. Push the repository to GitHub (if not already pushed).
2. In Streamlit Cloud, click **New app**.
3. Select the repository and branch.
4. Set the **Python version** to `3.12`.
5. Click **Deploy**.

The app will automatically install dependencies from `requirements.txt` and start.

## Runtime Configuration

Streamlit Cloud automatically detects the Python version from the `runtime.txt` file if present. Since we are using Python 3.12, you can omit `runtime.txt`; Streamlit Cloud will use the latest supported version.

## Local Testing

```bash
streamlit run app.py
```

## License

MIT