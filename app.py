import base64
import os
from pathlib import Path
from typing import List

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from sklearn.feature_extraction.text import HashingVectorizer
import difflib
from automation.agent_core import propose_actions
from automation.github_tools import check_path, get_file, put_file, GitHubError
from image_core import generate_image_free
import re

load_dotenv()

DOC_DIR = Path("documents")
COLLECTION_NAME = "rag_docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4
HISTORY_TURNS = 6

# ---------------------------------------------------------------
# Defaults. Asli values Streamlit Secrets mein rakho (sirf owner dekh sakta hai):
#   GROQ_API_KEY (ya jo provider ki key ho)
#   optional: PROVIDER, MODEL_NAME, BASE_URL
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
}

CSS = """
<style>
:root {
  --bg: #05060a;
  --panel: #0e1016;
  --text: #eef0f5;
  --muted: #8a8fa0;
  --border: #1d2030;
  --accent: #ffffff;
}
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: radial-gradient(ellipse 60% 45% at 50% 0%, rgba(120,130,170,0.18), transparent 70%),
              var(--bg) !important;
  color: var(--text) !important;
  font-family: "Inter", "Segoe UI", system-ui, sans-serif;
}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stSidebar"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.block-container { max-width: 900px; padding-top: 1.2rem; padding-bottom: 6rem; }

/* top nav: pill buttons (mode switch) */
[data-testid="stRadio"] > div { justify-content: center; }
[data-testid="stRadio"] [role="radiogroup"] { gap: 0.5rem; }
[data-testid="stRadio"] label {
  background: transparent; border: 1px solid var(--border); border-radius: 999px;
  padding: 0.35rem 1rem; cursor: pointer;
}
[data-testid="stRadio"] label:has(input:checked) { background: var(--panel); border-color: #3a3f55; }
[data-testid="stRadio"] label > div:first-child { display: none; }
[data-testid="stRadio"] label p { color: var(--muted) !important; font-size: 0.9rem; }
[data-testid="stRadio"] label:has(input:checked) p { color: var(--text) !important; }

/* hero: spotlight + two-line greeting */
.hero { text-align: center; margin: 9vh 0 2.2rem; }
.hero .label { color: var(--muted); font-size: 0.75rem; letter-spacing: 0.08em; margin-bottom: 1.2rem; }
.hero h1 { font-size: 2.1rem; font-weight: 300; color: #9aa0b2; margin: 0; }
.hero .sub { font-size: 2.1rem; font-weight: 300; color: var(--text); margin: 0.1rem 0 0; }
.hero b { font-weight: 500; }

/* input card */
[data-testid="stChatInput"] {
  background: var(--panel) !important; border: 1px solid var(--border) !important;
  border-radius: 18px !important; box-shadow: 0 20px 60px rgba(0,0,0,0.5);
}
[data-testid="stChatInput"] textarea { color: var(--text) !important; background: transparent !important; }
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; }
[data-testid="stChatInput"] button { color: var(--bg) !important; background: var(--text) !important; border-radius: 999px !important; }

/* bottom input bar: Streamlit ki default light patti ko dark karo */
[data-testid="stBottom"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"], [data-testid="stBottomBlockContainer"] > div {
  background: transparent !important;
  background-color: transparent !important;
}
[data-testid="stChatInput"] div[data-baseweb="textarea"],
[data-testid="stChatInput"] div[data-baseweb="base-input"],
[data-testid="stChatInput"] > div {
  background: var(--panel) !important;
  background-color: var(--panel) !important;
}

/* suggestion cards */
.stButton > button {
  border-radius: 14px; background: var(--panel); color: var(--text);
  border: 1px solid var(--border); font-size: 0.82rem; padding: 0.9rem 0.9rem;
  width: 100%; min-height: 4.2rem; text-align: left; white-space: normal; line-height: 1.35;
  justify-content: flex-start;
}
.stButton > button:hover { border-color: #3a3f55; color: var(--text); background: #14161f; }

[data-testid="stChatMessage"] { background: transparent; padding: 0.35rem 0; }
[data-testid="stExpander"] { background: var(--panel); border: 1px solid var(--border) !important; border-radius: 14px; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] p { color: var(--text) !important; }
[data-testid="stFileUploader"] section { background: var(--bg) !important; border: 1px dashed var(--border) !important; border-radius: 12px; }
[data-testid="stAlert"] { border-radius: 12px; }
.stCaption, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }

@media (max-width: 640px) {
  .block-container { padding-left: 0.8rem; padding-right: 0.8rem; }
  .hero { margin: 5vh 0 1.4rem; }
  .hero h1, .hero .sub { font-size: 1.5rem; }
  .stButton > button { min-height: 3.6rem; font-size: 0.78rem; }
}
</style>
"""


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


def build_llm(kind, api_key, model, base_url):
    if kind == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=0, google_api_key=api_key)
    if kind == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=0, api_key=api_key)
    from langchain_openai import ChatOpenAI
    kwargs = {"model": model, "temperature": 0, "api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def load_llm():
    """Sab kuch Secrets se (ya defaults se). UI mein kuch nahi dikhta."""
    name = get_secret("PROVIDER") or DEFAULT_PROVIDER
    cfg = PROVIDERS.get(name, PROVIDERS[DEFAULT_PROVIDER])
    api_key = get_secret(cfg["secret"])
    model = get_secret("MODEL_NAME") or cfg["model"]
    base_url = get_secret("BASE_URL") or cfg["base_url"]
    if not api_key or not model:
        return name, None, model
    try:
        return name, build_llm(cfg["kind"], api_key, model, base_url), model
    except Exception:
        return name, None, model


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
        "When explaining a topic, add up to 2 visuals only where a picture really aids understanding (a process, a structure, an object). Place each one exactly where it belongs in your answer, in this format: [IMAGE: short English description of a clean educational illustration]. Do not use this format otherwise.\n"
        "Below is context from the user's documents. If the question is related to it, "
        "answer using that context. If it is not related, answer from your general knowledge.\n\n"
        f"Documents context:\n{context or 'No documents are loaded.'}\n\n"
        f"Previous conversation:\n{past or 'None.'}\n\n"
        f"User question: {question}"
    )
    response = llm.invoke(prompt)
    sources = [{"content": d.page_content[:200] + "...", "metadata": d.metadata} for d in docs]
    return to_text(response.content), sources


SUGGESTIONS = [
    "Summarize my documents",
    "Explain the RAG pipeline with a visual",
    "Draw a dog in a park",
    "Write a short poem about the sea",
]


def chat_view(provider_name, llm, model):
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = build_vectorstore()
    if "history" not in st.session_state:
        st.session_state.history = []
    if "indexed" not in st.session_state:
        st.session_state.indexed = set()

    if llm is None:
        st.error("Setup incomplete. Owner: Streamlit Secrets mein API key daalo.")

    clicked = None
    if not st.session_state.history:
        st.markdown(
            '<div class="hero"><p class="label">AI ASSISTANT</p>'
            '<h1>Good to see you</h1><p class="sub">I am <b>ready to help</b> you</p></div>',
            unsafe_allow_html=True)
        cols = st.columns(len(SUGGESTIONS))
        for col, text in zip(cols, SUGGESTIONS):
            with col:
                if st.button(text, key=f"chip_{text}", use_container_width=True):
                    clicked = text

    st.caption(f"{provider_name} · {model}")

    with st.expander("Documents (optional)"):
        st.caption("Files `documents/` folder se apne aap load hoti hain. Yahan upload karne se wo is session mein add ho jaati hain.")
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

    for i, (q, a, src) in enumerate(st.session_state.history):
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            render_rich_answer(a, key_prefix=f"h{i}")
            if i in st.session_state.get("chat_images", {}):
                img_data, img_mime = st.session_state.chat_images[i]
                show_image(img_data, img_mime, f"image_{i+1}.{'jpg' if 'jpeg' in img_mime else 'png'}")
            if src:
                with st.expander("Sources"):
                    for s in src:
                        st.caption(s["content"])

    typed = st.chat_input("Ask anything...")
    prompt = typed or clicked
    if prompt and is_image_request(prompt):
        handle_image_chat(prompt)
        prompt = None

    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)

        sources = []
        with st.chat_message("assistant"):
            if llm is None:
                answer = "Abhi jawab nahi de sakta. Thodi der baad try karo."
                st.warning(answer)
            else:
                try:
                    with st.spinner("Thinking..."):
                        answer, sources = answer_question(
                            llm, st.session_state.vectorstore, prompt, st.session_state.history)
                    render_rich_answer(answer, key_prefix="live")
                    if sources:
                        with st.expander("Sources"):
                            for s in sources:
                                st.caption(s["content"])
                except Exception as e:
                    answer = f"Error aaya: {e}"
                    st.error(answer)

        st.session_state.history.append((prompt, answer, sources))


def automation_view(llm):
    st.caption("AI plan banata hai. Tum approve karoge tab hi GitHub par commit hoga.")

    admin_pw = get_secret("ADMIN_PASSWORD")
    if not admin_pw:
        st.error("ADMIN_PASSWORD Secrets mein set karo. Tab tak ye section lock rahega.")
        return
    if not st.session_state.get("auto_authed"):
        pw = st.text_input("Admin password", type="password", key="auto_pw")
        if st.button("Unlock", key="auto_unlock"):
            if pw == admin_pw:
                st.session_state.auto_authed = True
                st.rerun()
            st.error("Galat password.")
        return

    gh_token = get_secret("GITHUB_TOKEN")
    repo = get_secret("GITHUB_REPO") or "shikharrathi/rag-agent-system"
    if not gh_token:
        st.error("GITHUB_TOKEN Secrets mein set karo.")
        return
    if llm is None:
        st.error("Model set nahi hai. Secrets mein API key check karo.")
        return

    st.session_state.setdefault("auto_log", [])
    task = st.text_area("Kya change karna hai?",
                        placeholder="e.g. README mein deployment steps add karo",
                        key="auto_task")

    col1, col2 = st.columns([3, 1])
    if col1.button("Propose changes", type="primary", use_container_width=True,
                   key="auto_propose") and task.strip():
        with st.spinner("Plan bana raha hoon..."):
            try:
                st.session_state.auto_plan = propose_actions(llm, task)
                st.session_state.auto_decisions = {}
            except Exception as e:
                st.error(f"Model error: {e}")
    if col2.button("Clear", use_container_width=True, key="auto_clear"):
        st.session_state.pop("auto_plan", None)
        st.session_state.pop("auto_decisions", None)

    plan = st.session_state.get("auto_plan")
    if not plan:
        st.caption("Upar task likho aur Propose changes dabao.")
        return

    st.markdown(f"**Plan:** {plan.get('summary', '')}")
    for q in plan.get("questions", []):
        st.info(q)
    actions = plan.get("actions", [])
    if not actions:
        st.caption("Model ne koi action propose nahi kiya.")

    decisions = st.session_state.auto_decisions
    for i, act in enumerate(actions):
        with st.container(border=True):
            # Permission gate: sirf allowed action type
            if act.get("type") != "update_file":
                st.error(f"Action type allowed nahi: {act.get('type')}")
                continue
            # Permission gate: sirf allowed paths
            try:
                path = check_path(act.get("path"))
            except GitHubError as e:
                st.error(str(e))
                continue

            new_content = act.get("content", "")
            message = act.get("message") or f"Update {path}"
            st.markdown(f"**{i+1}. Update `{path}`**")
            st.caption(f"Commit message: {message}")

            try:
                current, _ = get_file(repo, path, gh_token)
            except Exception as e:
                st.error(f"GitHub se file nahi padh paaye: {e}")
                continue
            diff = "\n".join(difflib.unified_diff(
                (current or "").splitlines(), new_content.splitlines(),
                fromfile=f"{path} (current)", tofile=f"{path} (proposed)", lineterm=""))
            with st.expander("Changes (diff)", expanded=True):
                st.code(diff or "(koi change nahi)", language="diff")

            state = decisions.get(i)
            if state == "approved":
                st.success("Committed.")
            elif state == "rejected":
                st.caption("Rejected.")
            else:
                a, b = st.columns(2)
                # Permission gate: sirf click par commit
                if a.button("Approve & commit", key=f"auto_ok_{i}", type="primary",
                            use_container_width=True):
                    try:
                        url = put_file(repo, path, new_content, message, gh_token)
                        decisions[i] = "approved"
                        st.session_state.auto_log.append(f"APPROVED {path}: {url}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Commit fail hua: {e}")
                if b.button("Reject", key=f"auto_no_{i}", use_container_width=True):
                    decisions[i] = "rejected"
                    st.session_state.auto_log.append(f"REJECTED {path}")
                    st.rerun()

    if st.session_state.auto_log:
        st.divider()
        st.markdown("**Activity log (is session ka)**")
        for line in st.session_state.auto_log:
            st.caption(line)


def show_image(data, mime, filename, caption=None):
    """Image dikhata hai, aur top-right corner mein chhota download button."""
    b64 = base64.b64encode(data).decode("ascii")
    st.markdown(
        f'''<div style="position:relative;display:block;width:100%;">
<img src="data:{mime};base64,{b64}" style="width:100%;display:block;border-radius:14px;"/>
<a href="data:{mime};base64,{b64}" download="{filename}" style="position:absolute;top:10px;right:10px;background:rgba(20,20,19,0.78);color:#f1efe8;padding:4px 10px;border-radius:999px;font-size:12px;text-decoration:none;border:1px solid #33312d;">&#11015; Download</a>
</div>''',
        unsafe_allow_html=True,
    )
    if caption:
        st.caption(caption)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_image(prompt):
    """Same visual dobara bane to cache se aaye, chat reload par slow na ho."""
    return generate_image_free(prompt, get_secret("CLOUDFLARE_ACCOUNT_ID"),
                               get_secret("CLOUDFLARE_API_TOKEN"))


IMAGE_TAG = re.compile(r"\[IMAGE:\s*(.+?)\]", re.I)
MAX_VISUALS = 2


def render_rich_answer(text, key_prefix="x"):
    """Answer ko text + inline images ke saath dikhata hai. [IMAGE: ...] tags ki jagah image aati hai."""
    pos = 0
    shown = 0
    for m in IMAGE_TAG.finditer(text):
        chunk = text[pos:m.start()].strip()
        if chunk:
            st.markdown(chunk)
        desc = m.group(1).strip()
        if shown < MAX_VISUALS:
            shown += 1
            try:
                data, mime = cached_image(desc)
                show_image(data, mime, f"visual_{shown}.{'jpg' if 'jpeg' in mime else 'png'}", desc)
            except Exception as e:
                st.caption(f"(Visual load nahi hua: {desc}) Error: {e}")
        pos = m.end()
    rest = IMAGE_TAG.sub("", text[pos:]).strip()
    if rest:
        st.markdown(rest)


IMAGE_KEYWORDS = [
    "generate an image", "generate image", "create an image", "create image",
    "make an image", "draw ", "image of", "picture of", "photo of",
    "image banao", "image bana", "tasveer banao", "photo banao",
]


def is_image_request(text):
    t = text.strip().lower()
    if t.startswith(("/image", "/img", "image ", "image:", "draw ", "photo of ", "picture of ")):
        return True
    return any(k in t for k in IMAGE_KEYWORDS)


def handle_image_chat(prompt):
    """Chat ke andar hi image bana kar dikhata hai."""
    text = re.sub(r"^\s*/(image|img)\s*", "", prompt, flags=re.I).strip() or prompt
    idx = len(st.session_state.history)
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Image bana raha hoon..."):
            try:
                data, mime = generate_image_free(text, get_secret("CLOUDFLARE_ACCOUNT_ID"),
                                                     get_secret("CLOUDFLARE_API_TOKEN"))
                st.session_state.setdefault("chat_images", {})[idx] = (data, mime)
                answer = f"Image: {text}"
                show_image(data, mime, f"image_{idx+1}.{'jpg' if 'jpeg' in mime else 'png'}")
            except Exception as e:
                answer = f"Image nahi bani: {e}"
                st.error(answer)
    st.session_state.history.append((prompt, answer, []))


def main():
    st.set_page_config(page_title="AI Assistant", page_icon="✦",
                       layout="centered", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)

    provider_name, llm, model = load_llm()
    mode = st.radio("Mode", ["Chat", "Automation"], horizontal=True,
                    label_visibility="collapsed", key="mode")
    if mode == "Chat":
        chat_view(provider_name, llm, model)
    else:
        automation_view(llm)


if __name__ == "__main__":
    main()
