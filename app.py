import os
from pathlib import Path
from typing import TypedDict, List, Dict, Any

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langgraph.graph import StateGraph, START, END

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
DOC_DIR = Path("documents")
COLLECTION_NAME = "rag_docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4


def get_api_key():
    """Streamlit Secrets se key lo, na mile to .env (local) se."""
    try:
        key = st.secrets["OPENAI_API_KEY"]
    except Exception:
        key = None
    return key or os.getenv("OPENAI_API_KEY")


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
    api_key = get_api_key()
    if not api_key:
        st.error("OPENAI_API_KEY nahi mili. Streamlit Secrets mein key daalo.")
        return None

    DOC_DIR.mkdir(exist_ok=True)
    docs = load_documents(DOC_DIR)
    if not docs:
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
                                              chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    # In-memory Chroma: har build fresh hota hai, duplicate chunks nahi bante
    return Chroma.from_documents(chunks, embeddings, collection_name=COLLECTION_NAME)


def make_graph(vs):
    api_key = get_api_key()
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0, api_key=api_key)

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
            if vs is None:
                answer = "Koi document load nahi hai. Pehle sidebar se files upload karo."
                st.warning(answer)
            else:
                with st.spinner("Soch raha hoon..."):
                    graph = make_graph(vs)
                    result = graph.invoke({"question": prompt, "answer": "",
                                           "sources": [], "context": []})
                answer = result["answer"]
                sources = result["sources"]
                st.markdown(answer)
                if sources:
                    with st.expander("Sources"):
                        for s in sources:
                            st.caption(s["content"])

        st.session_state.history.append((prompt, answer, sources))


if __name__ == "__main__":
    main()
