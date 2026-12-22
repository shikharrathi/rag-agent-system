import os
from pathlib import Path
from typing import TypedDict, List, Dict, Any

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import HashingVectorizer
from langgraph.graph import StateGraph, START, END

load_dotenv()

DOC_DIR = Path("documents")
COLLECTION_NAME = "rag_docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4

# kind: "openai" = OpenAI-compatible API, "google" / "anthropic" = native SDK
PROVIDERS = {
    "OpenAI": {"secret": "OPENAI_API_KEY", "kind": "openai",
               "model": "gpt-4o-mini", "base_url": ""},
    "Google Gemini": {"secret": "GOOGLE_API_KEY", "kind": "google",
                      "model": "gemini-2.5-flash", "base_url": ""},
    "Anthropic Claude": {"secret": "ANTHROPIC_API_KEY", "kind": "anthropic",
                         "model": "claude-sonnet-4-5", "base_url": ""},
    "DeepSeek": {"secret": "DEEPSEEK_API_KEY", "kind": "openai",
                 "model": "deepseek-chat", "base_url": "https://api.deepseek.com"},
    "NVIDIA": {"secret": "NVIDIA_API_KEY", "kind": "openai",
               "model": "nvidia/llama-3.1-nemotron-70b-instruct",
               "base_url": "https://integrate.api.nvidia.com/v1"},
    "Custom (OpenAI-compatible)": {"secret": "CUSTOM_API_KEY", "kind": "openai",
                                   "model": "", "base_url": ""},
}


def get_secret(name):
    """Streamlit Secrets se lo, na mile to .env / environment se."""
    try:
        value = st.secrets[name]
    except Exception:
        value = None
    return value or os.getenv(name)


class HashingEmbeddings(Embeddings):
    """Bina model download ke, local embeddings (scikit-learn HashingVectorizer).
    Koi bhi chat provider chale, embeddings ke liye koi key ya model nahi chahiye.
    Ye keyword based hai, to semantic search kuch kam accurate hai."""

    def __init__(self, n_features: int = 4096):
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
        )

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


class AgentState(TypedDict):
    question: str
    answer: str
    sources: List[Dict[str, Any]]
    context: List[str]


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
    # In-memory Chroma: har build fresh hota hai, duplicate chunks nahi bante
    return Chroma.from_documents(chunks, get_embeddings(), collection_name=COLLECTION_NAME)


def make_graph(vs, llm):
    def retrieve(state: AgentState):
        docs = vs.similarity_search(state["question"], k=TOP_K)
        return {
            "context": [d.page_content for d in docs],
            "sources": [{"content": d.page_content[:200] + "...",
                         "metadata": d.metadata} for d in docs],
        }

    def think(state: AgentState):
        ctx = "\n\n".join(state["context"]) if state["context"] else "No context retrieved."
        prompt = (
            "Answer the question using ONLY the context below.\n"
            "If the answer is not in the context, say \"I couldn't find this in the documents.\"\n\n"
            f"Context:\n{ctx}\n\nQuestion: {state['question']}"
        )
        response = llm.invoke(prompt)
        return {"answer": response.content}

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("think", think)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "think")
    graph.add_edge("think", END)
    return graph.compile()


def sidebar_model_picker():
    """Sidebar mein provider, key, model aur (zaroorat ho to) base URL. Key sirf session mein rehti hai."""
    st.header("Model")
    name = st.selectbox("Provider", list(PROVIDERS), key="provider")
    cfg = PROVIDERS[name]

    api_key = st.text_input("API key", value=get_secret(cfg["secret"]) or "",
                            type="password", key=f"key_{name}")
    model = st.text_input("Model name", value=cfg["model"], key=f"model_{name}")

    base_url = cfg["base_url"]
    if name.startswith("Custom"):
        base_url = st.text_input("Base URL (jaise https://api.moonshot.ai/v1)",
                                 key="custom_base_url")

    llm = None
    if api_key and model:
        try:
            llm = build_llm(cfg, api_key.strip(), model.strip(), base_url.strip())
        except Exception as e:
            st.error(f"Model set nahi ho paaya: {e}")
    else:
        st.info("Key aur model naam daalo.")

    st.caption("Key kahin save nahi hoti, sirf is browser session mein rehti hai.")
    return name, llm


def main():
    st.set_page_config(page_title="RAG Agent", page_icon="🤖")
    st.title("RAG + Agent Question Answerer")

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
        uploaded = st.file_uploader("txt, md ya PDF upload karo",
                                    type=["txt", "md", "pdf"],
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
                with st.expander("Sources"):
                    for s in src:
                        st.caption(s["content"])

    prompt = st.chat_input("Sawaal poocho:")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)

        vs = st.session_state.vectorstore
        sources = []
        with st.chat_message("assistant"):
            if llm is None:
                answer = "Sidebar mein API key aur model naam daalo."
                st.warning(answer)
            elif vs is None:
                answer = "Koi document load nahi hai. Pehle sidebar se files upload karo."
                st.warning(answer)
            else:
                try:
                    with st.spinner("Soch raha hoon..."):
                        graph = make_graph(vs, llm)
                        result = graph.invoke({"question": prompt, "answer": "",
                                               "sources": [], "context": []})
                    answer = result["answer"]
                    sources = result["sources"]
                    st.markdown(answer)
                    if sources:
                        with st.expander("Sources"):
                            for s in sources:
                                st.caption(s["content"])
                except Exception as e:
                    answer = f"Error aaya: {e}"
                    st.error(answer)

        st.session_state.history.append((prompt, answer, sources))


if __name__ == "__main__":
    main()
