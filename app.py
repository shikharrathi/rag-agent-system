import os
from pathlib import Path
from typing import List, Dict, Any

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from sklearn.feature_extraction.text import HashingVectorizer

load_dotenv()

DOC_DIR = Path("documents")
COLLECTION_NAME = "rag_docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4
HISTORY_TURNS = 6

# ---------------------------------------------------------------
# DEFAULT SETTINGS (yahan se permanent ho jata hai)
# API key Streamlit Secrets mein rakho, yahan nahi.
# kind: "openai" = OpenAI-compatible, "google", "anthropic"
# ---------------------------------------------------------------
DEFAULT_PROVIDER = "Groq"

PROVIDERS = {
    "Groq": {"secret": "GROQ_API_KEY", "kind": "openai",
             "model": "openai/gpt-oss-20b",
             "base_url": "https://api.groq.com/openai/v1"},
    "OpenAI": {"secret": "OPENAI_API_KEY", "kind": "openai",
               "model": "gpt-4o-mini", "base_url": ""},
    "Google Gemini": {"secret": "GOOGLE_API_KEY", "kind": "google",
                      "model": "gemini-3.5-flash-lite", "base_url": ""},
    "Anthropic Claude": {"secret": "ANTHROPIC_API_KEY", "kind": "anthropic",
                         "model": "claude-sonnet-4-5", "base_url": ""},
    "DeepSeek": {"secret": "DEEPSEEK_API_KEY", "kind": "openai",
                 "model": "deepseek-chat", "base_url": "https://api.deepseek.com"},
    "NVIDIA": {"secret": "NVIDIA_API_KEY", "kind": "openai",
               "model": "", "base_url": "https://integrate.api.nvidia.com/v1"},
    "Custom (OpenAI-compatible)": {"secret": "CUSTOM_API_KEY", "kind": "openai",
                                   "model": "", "base_url": ""},
}


def get_secret(name):
    try:
        value = st.secrets[name]
    except Exception:
        value = None
    return value or os.getenv(name)


class HashingEmbeddings(Embeddings):
    """Local embeddings, koi model download ya extra key nahi."""

    def __init__(self, n_features: int = 4096):
        self.vectorizer = HashingVectorizer(
            n_features=n_features, ngram_range=(1, 2),
            alternate_sign=False, norm="l2")

    def _embed(self, texts):
        return self.vectorizer.transform(texts).toarray().tolist()

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


@st.cache_resource
def get_embeddings():
    return HashingEmbeddings()


def build_llm(cfg, api_key, model, base_url):
    if cfg["kind"] == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=0, google_api_key=api_key)
    if cfg["kind"] == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=0, api_key=api_key)
    from langchain_openai import ChatOpenAI
    kwargs = {"model": model, "temperature": 0, "api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def to_text(content):
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def load_documents(doc_dir: Path) -> List[Document]:
    docs = []
    for f in sorted(doc_dir.rglob("*")):
        suffix = f.suffix.lower()
        if suffix not in {".txt", ".md", ".pdf"}:
            continue
        try:
            if suffix == ".pdf":
                reader = PdfReader(str(f))
                for i, page in enumerate(reader.pages, start=1):
                    text = page.extract_text() or ""
                    if text.strip():
                        docs.append(Document(page_content=text,
                                             metadata={"source": f.name, "page": i}))
            else:
                text = f.read_text(encoding="utf-8", errors="ignore")
                if text.strip():
                    docs.append(Document(page_content=text,
                                         metadata={"source": f.name, "page": 1}))
        except Exception as e:
            st.warning(f"{f.name} read nahi ho paaya: {e}")
    return docs


def build_vectorstore():
    DOC_DIR.mkdir(exist_ok=True)
    docs = load_documents(DOC_DIR)
    if not docs:
        return None
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
                                              chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    return Chroma.from_documents(chunks, get_embeddings(), collection_name=COLLECTION_NAME)


def answer_question(llm, vs, question, history):
    docs = vs.similarity_search(question, k=TOP_K) if vs is not None else []
    context = "\n\n".join(d.page_content for d in docs)
    past = "\n".join(f"User: {q}\nAssistant: {a}" for q, a, _ in history[-HISTORY_TURNS:])
    prompt = (
        "You are a helpful AI assistant. Always answer in English only, even if the "
        "user writes in Hindi or Hinglish. Do not use Hindi in your answers.\n"
        "Below is context from the user's documents. If the question is related to it, "
        "answer using that context. If it is not related, answer from your general knowledge.\n\n"
        f"Documents context:\n{context or 'No documents are loaded.'}\n\n"
        f"Previous conversation:\n{past or 'None.'}\n\n"
        f"User question: {question}"
    )
    response = llm.invoke(prompt)
    sources = [{"content": d.page_content[:200] + "...", "metadata": d.metadata} for d in docs]
    return to_text(response.content), sources


def sidebar_model_picker():
    st.header("Model")
    names = list(PROVIDERS)
    name = st.selectbox("Provider", names, index=names.index(DEFAULT_PROVIDER), key="provider")
    cfg = PROVIDERS[name]

    api_key = st.text_input("API key", value=get_secret(cfg["secret"]) or "",
                            type="password", key=f"key_{name}")
    model = st.text_input("Model name", value=cfg["model"], key=f"model_{name}")

    base_url = cfg["base_url"]
    if cfg["kind"] == "openai":
        base_url = st.text_input("Base URL", value=cfg["base_url"], key=f"url_{name}")

    llm = None
    if api_key.strip() and model.strip():
        try:
            llm = build_llm(cfg, api_key.strip(), model.strip(), base_url.strip())
        except Exception as e:
            st.error(f"Model set nahi ho paaya: {e}")
    else:
        st.info("API key aur model naam daalo.")
    return name, llm


def main():
    st.set_page_config(page_title="AI Assistant", page_icon="🤖")
    st.title("AI Assistant")

    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = build_vectorstore()
    if "history" not in st.session_state:
        st.session_state.history = []
    if "indexed" not in st.session_state:
        st.session_state.indexed = set()

    with st.sidebar:
        provider_name, llm = sidebar_model_picker()
        st.divider()
        st.header("Documents")
        st.caption("Jo files `documents/` folder mein hain, wo apne aap load hoti hain. "
                   "Yahan upload karoge to wo is session ke liye add ho jaayengi.")
        uploaded = st.file_uploader("txt, md ya PDF", type=["txt", "md", "pdf"],
                                    accept_multiple_files=True)
        new_files = [u for u in (uploaded or []) if u.name not in st.session_state.indexed]
        if new_files:
            DOC_DIR.mkdir(exist_ok=True)
            for u in new_files:
                (DOC_DIR / u.name).write_bytes(u.getbuffer())
                st.session_state.indexed.add(u.name)
            with st.spinner("Index ban raha hai..."):
                st.session_state.vectorstore = build_vectorstore()

    st.caption(f"Provider: {provider_name}")

    for q, a, src in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            st.markdown(a)
            if src:
                with st.expander("Documents se sources"):
                    for s in src:
                        st.caption(s["content"])

    prompt = st.chat_input("Kuch bhi poocho...")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)

        sources = []
        with st.chat_message("assistant"):
            if llm is None:
                answer = "Sidebar mein API key aur model naam check karo."
                st.warning(answer)
            else:
                try:
                    with st.spinner("Soch raha hoon..."):
                        answer, sources = answer_question(
                            llm, st.session_state.vectorstore, prompt, st.session_state.history)
                    st.markdown(answer)
                    if sources:
                        with st.expander("Documents se sources"):
                            for s in sources:
                                st.caption(s["content"])
                except Exception as e:
                    answer = f"Error aaya: {e}"
                    st.error(answer)

        st.session_state.history.append((prompt, answer, sources))


if __name__ == "__main__":
    main()
