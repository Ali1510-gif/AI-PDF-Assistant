import streamlit as st
import tempfile

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

# -------------------- CONFIG --------------------
st.set_page_config(page_title="AI PDF Assistant", layout="wide", page_icon="📄")

# -------------------- CSS --------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}
.main-container {
    max-width: 900px;
    margin: auto;
}
.header {
    text-align: center;
    margin-bottom: 20px;
}
.user-msg {
    background: linear-gradient(135deg, #2563eb, #3b82f6);
    color: white;
    padding: 12px;
    border-radius: 15px;
    margin: 10px 0;
    text-align: right;
}
.bot-msg {
    background: rgba(255,255,255,0.08);
    padding: 12px;
    border-radius: 15px;
    margin: 10px 0;
}
</style>
""", unsafe_allow_html=True)

# -------------------- VECTOR DB --------------------
@st.cache_resource
def create_vector_db(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(
        api_key=st.secrets["OPENAI_API_KEY"]
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def get_prompt():
    return ChatPromptTemplate.from_template("""
    Answer based only on the context below:

    {context}

    Question: {question}
    """)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# -------------------- SESSION --------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.title("⚙️ Controls")

    uploaded_file = st.file_uploader("Upload PDF", type="pdf")

    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            path = tmp.name

        with st.spinner("Processing PDF..."):
            st.session_state.vectorstore = create_vector_db(path)

        st.success("✅ PDF Ready")

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# -------------------- UI --------------------
st.markdown("<div class='main-container'>", unsafe_allow_html=True)

st.markdown("""
<div class='header'>
    <h1>📄 AI PDF Assistant</h1>
    <p>Chat with your document</p>
</div>
""", unsafe_allow_html=True)

if not st.session_state.vectorstore:
    st.info("Upload a PDF to start")

query = st.chat_input("Ask something...")

# -------------------- CHAT --------------------
if query:
    if not st.session_state.vectorstore:
        st.warning("Upload PDF first")
    else:
        st.session_state.chat_history.append(("user", query))

        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(query)

        context = format_docs(docs)
        prompt = get_prompt()

        llm = ChatOpenAI(
            model="gpt-4o-mini",
            api_key=st.secrets["OPENAI_API_KEY"]
        )

        with st.spinner("Thinking..."):
            response = llm.invoke(prompt.format(context=context, question=query))
            answer = response.content

        st.session_state.chat_history.append(("bot", answer))

# -------------------- DISPLAY --------------------
for role, msg in st.session_state.chat_history:
    if role == "user":
        st.markdown(f"<div class='user-msg'>🧑 {msg}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='bot-msg'>🤖 {msg}</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
