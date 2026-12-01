import os
import tempfile
import streamlit as st

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Intelligent Document QA",
    page_icon="📚",
    layout="wide"
)

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------- PROFESSIONAL LIGHT THEME ----------------
st.markdown("""
<style>
:root {
    --primary-color: #8EAA96;
}

.stApp {
    background-color: #F6F5EF;
    color: #34443A;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Headings */
h1, h2, h3 {
    color: #405B4B !important;
    font-weight: 650 !important;
}

/* Normal text */
p, label, .stMarkdown {
    color: #526157;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #EDF0E9;
    border-right: 1px solid #DCE3D9;
}

/* Buttons */
.stButton > button {
    background-color: #8EAA96 !important;
    color: #FFFFFF !important;
    border: 1px solid #8EAA96 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

.stButton > button:hover {
    background-color: #789783 !important;
    border-color: #789783 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE3D9;
    border-radius: 12px;
    padding: 12px;
}

/* Text input */
.stTextInput input {
    background-color: #FFFFFF !important;
    color: #34443A !important;
    border: 1px solid #D4DED3 !important;
    border-radius: 8px !important;
}

/* Slider colour */
div[data-baseweb="slider"] [role="slider"] {
    background-color: #8EAA96 !important;
    border-color: #789783 !important;
}

div[data-baseweb="slider"] > div > div {
    background-color: #DCE7DD;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E0E6DC;
    padding: 16px;
    border-radius: 12px;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE3D9;
    border-radius: 10px;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 9px;
}

/* Header card */
.header-card {
    background: #E5EDE5;
    padding: 28px;
    border-radius: 16px;
    border: 1px solid #D8E2D7;
    margin-bottom: 25px;
}

.header-card h1 {
    color: #405B4B !important;
    margin-bottom: 8px;
}

.header-card p {
    color: #52675A !important;
    margin-bottom: 0;
}

hr {
    border-color: #DCE3D9;
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------
st.markdown("""
<div class="header-card">
    <h1>📚 Intelligent Document QA</h1>
    <p>Your AI-powered PDF assistant</p>
    <p>Upload documents, ask questions and get answers
    with relevant source references.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------
defaults = {
    "vector_database": None,
    "llm": None,
    "file_names": [],
    "total_pages": 0,
    "total_chunks": 0,
    "messages": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------- SIDEBAR SETTINGS ----------------
with st.sidebar:
    st.header("⚙️ Settings")

    chunk_size = st.slider(
        "Chunk Size",
        min_value=500,
        max_value=2000,
        value=1000,
        step=100
    )

    chunk_overlap = st.slider(
        "Chunk Overlap",
        min_value=50,
        max_value=500,
        value=200,
        step=50
    )

    number_sources = st.slider(
        "Number of Sources",
        min_value=1,
        max_value=6,
        value=3
    )

    st.divider()

    st.caption("Built using Python, LangChain, FAISS and Groq.")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("🔄 Reset Documents", use_container_width=True):
        st.session_state.vector_database = None
        st.session_state.llm = None
        st.session_state.file_names = []
        st.session_state.total_pages = 0
        st.session_state.total_chunks = 0
        st.session_state.messages = []
        st.rerun()


# ---------------- PDF PROCESSING ----------------
def process_pdfs(uploaded_files):
    all_documents = []

    for uploaded_file in uploaded_files:
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            loader = PyPDFLoader(temp_path)
            documents = loader.load()

            for document in documents:
                document.metadata["file_name"] = uploaded_file.name

            all_documents.extend(documents)

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    return all_documents


# ---------------- EMBEDDINGS ----------------
@st.cache_resource
def create_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# ---------------- LLM ----------------
def create_llm():
    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        api_key=GROQ_API_KEY
    )


# ---------------- ANSWER GENERATION ----------------
def get_answer(question, vector_database, llm, source_count):

    relevant_docs = vector_database.similarity_search(
        question,
        k=source_count
    )

    context = "\n\n".join(
        f"Document: {doc.metadata.get('file_name', 'PDF')}\n"
        f"Page: {doc.metadata.get('page', 0) + 1}\n"
        f"Content: {doc.page_content}"
        for doc in relevant_docs
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an intelligent document assistant.
            Answer using ONLY the supplied context.
            If the answer is not present, say it was not
            found in the uploaded documents.
            Do not invent information.
            Explain in simple, clear language.

            Context:
            {context}"""
        ),
        ("human", "{question}")
    ])

    response = llm.invoke(
        prompt.format_messages(
            context=context,
            question=question
        )
    )

    sources = []
    for doc in relevant_docs:
        sources.append({
            "file": doc.metadata.get("file_name", "PDF"),
            "page": doc.metadata.get("page", 0) + 1,
            "content": doc.page_content
        })

    return response.content, sources


# ---------------- API KEY CHECK ----------------
if not GROQ_API_KEY:
    st.error("Groq API key not found. Please check your .env file.")

else:

    # ---------------- UPLOAD DOCUMENTS ----------------
    st.subheader("📁 Upload Your Documents")
    st.write("Choose PDF files to begin asking questions.")

    uploaded_files = st.file_uploader(
        "Select PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("🚀 Process Documents", use_container_width=False):

        if not uploaded_files:
            st.warning("Please upload at least one PDF.")

        elif chunk_overlap >= chunk_size:
            st.warning("Chunk overlap must be smaller than chunk size.")

        else:
            try:
                with st.spinner("Reading and processing your documents..."):

                    documents = process_pdfs(uploaded_files)

                    readable_documents = [
                        doc for doc in documents
                        if doc.page_content.strip()
                    ]

                    if not readable_documents:
                        st.error(
                            "No readable text found. "
                            "Please upload text-based PDFs."
                        )

                    else:
                        splitter = RecursiveCharacterTextSplitter(
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap
                        )

                        chunks = splitter.split_documents(
                            readable_documents
                        )

                        embeddings = create_embeddings()

                        vector_database = FAISS.from_documents(
                            chunks,
                            embeddings
                        )

                        llm = create_llm()

                        st.session_state.vector_database = vector_database
                        st.session_state.llm = llm
                        st.session_state.file_names = [
                            file.name for file in uploaded_files
                        ]
                        st.session_state.total_pages = len(
                            readable_documents
                        )
                        st.session_state.total_chunks = len(chunks)
                        st.session_state.messages = []

                if st.session_state.vector_database is not None:
                    st.success("Documents processed successfully!")

            except Exception as e:
                st.error(f"Processing error: {e}")


# ---------------- DOCUMENT SUMMARY METRICS ----------------
if st.session_state.vector_database is not None:

    st.divider()
    st.subheader("📊 Document Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("PDF Files", len(st.session_state.file_names))
    col2.metric("Pages", st.session_state.total_pages)
    col3.metric("Text Chunks", st.session_state.total_chunks)

    with st.expander("📄 View Uploaded Documents"):
        for name in st.session_state.file_names:
            st.write(f"• {name}")


    # ---------------- QUESTION ANSWERING ----------------
    st.divider()
    st.subheader("💬 Ask Your Documents")

    st.caption("Ask a question based on the information in your PDFs.")

    question = st.text_input(
        "Enter your question",
        placeholder="Example: Explain the main objectives of this document..."
    )

    if st.button("✨ Get Answer"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            try:
                with st.spinner("Searching documents and generating your answer..."):

                    answer, sources = get_answer(
                        question,
                        st.session_state.vector_database,
                        st.session_state.llm,
                        number_sources
                    )

                st.session_state.messages.append({
                    "question": question,
                    "answer": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"Answer generation error: {e}")


    # ---------------- DISPLAY ANSWERS ----------------
    for index, item in enumerate(st.session_state.messages):

        st.markdown("---")
        st.markdown(f"**🧑 Your Question:** {item['question']}")

        st.markdown("### 🤖 AI Generated Answer")
        st.markdown(item["answer"])

        answer_text = (
            f"Question: {item['question']}\n\n"
            f"Answer:\n{item['answer']}"
        )

        st.download_button(
            "⬇️ Download Answer",
            data=answer_text,
            file_name=f"document_answer_{index + 1}.txt",
            mime="text/plain",
            key=f"download_{index}"
        )

        with st.expander("📚 View Source References"):
            for source in item["sources"]:
                st.markdown(
                    f"**{source['file']} — Page {source['page']}**"
                )
                st.write(source["content"])
                st.divider()

else:
    st.info("Upload and process your PDF documents to start asking questions.")