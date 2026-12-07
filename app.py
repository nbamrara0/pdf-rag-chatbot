
import os
import uuid
import tempfile
import streamlit as st

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(
    page_title="AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""


<style>

/* GLOBAL */
#MainMenu, footer {
    visibility: hidden;
}

/* Keep Streamlit header visible */
header {
    visibility: visible;
}

/* Sidebar toggle button */
[data-testid="stSidebarCollapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    display: block !important;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #ffffff !important;
    color: #000000 !important;
}

/* ALL TEXT BLACK */
.stApp p,
.stApp span,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp li,
.stApp strong,
.stApp small,
.stApp [data-testid="stMarkdownContainer"] {
    color: #000000 !important;
}

/* MAIN CONTAINER */
.block-container {
    max-width: 950px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

/* SIDEBAR */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background: #ffffff !important;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #dddddd;
}

[data-testid="stSidebar"] * {
    color: #000000 !important;
}

/* SIDEBAR BUTTONS */
.stButton button {
    background: #f5f5f5 !important;
    color: #000000 !important;
    border: 1px solid #cccccc !important;
    border-radius: 10px;
    width: 100%;
}

.stButton button:hover {
    background: #e8e8e8 !important;
    border-color: #999999 !important;
    color: #000000 !important;
}

/* MAIN TITLE */
.main-title {
    text-align: center;
    font-size: 34px;
    font-weight: 600;
    margin-top: 120px;
    margin-bottom: 20px;
    color: #000000 !important;
}

.subtitle {
    text-align: center;
    color: #555555 !important;
    font-size: 16px;
}

/* CHAT MESSAGES */
[data-testid="stChatMessage"] {
    background: #ffffff !important;
    border: none !important;
    padding: 15px 8px;
}

/* CHAT MESSAGE CONTENT */
[data-testid="stChatMessageContent"],
[data-testid="stChatMessageContent"] * {
    color: #000000 !important;
    background-color: transparent;
    line-height: 1.7;
}

/* CHAT INPUT AREA */
[data-testid="stBottom"],
[data-testid="stChatInputContainer"] {
    background: #ffffff !important;
}

/* CHAT INPUT BOX */
[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 1px solid #cccccc !important;
    border-radius: 15px !important;
}

/* INPUT TEXT */
[data-testid="stChatInput"] textarea {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    caret-color: #000000 !important;
}

/* PLACEHOLDER */
[data-testid="stChatInput"] textarea::placeholder {
    color: #777777 !important;
    -webkit-text-fill-color: #777777 !important;
}

/* INPUT FOCUS */
[data-testid="stChatInput"]:focus-within {
    border: 1px solid #777777 !important;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background: #ffffff !important;
    border: 1px dashed #aaaaaa !important;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stFileUploader"] * {
    color: #000000 !important;
}

/* EXPANDER */
[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid #dddddd !important;
    border-radius: 10px;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
    color: #000000 !important;
}

/* ALERTS AND STATUS */
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #000000 !important;
}

/* NUMBER BADGES */
[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #dddddd;
}

/* DIVIDER */
hr {
    border-color: #dddddd !important;
}

/* SCROLLBAR */
::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-thumb {
    background: #bbbbbb;
    border-radius: 10px;
}

/* MOBILE RESPONSIVE DESIGN */
@media only screen and (max-width: 768px) {

    .stApp {
        width: 100% !important;
        overflow-x: hidden !important;
    }

    [data-testid="stMain"] {
        width: 100% !important;
    }

    .block-container {
        max-width: 100% !important;
        padding: 1rem 0.8rem 6rem 0.8rem !important;
    }

    .main-title {
        font-size: 25px !important;
        margin-top: 30px !important;
        margin-bottom: 15px !important;
    }

    .subtitle {
        font-size: 14px !important;
    }

    [data-testid="stChatMessage"] {
        padding: 10px 2px !important;
    }

    [data-testid="stChatMessageContent"] {
        font-size: 14px !important;
        overflow-wrap: anywhere !important;
    }

    [data-testid="stChatInput"] {
        width: 100% !important;
    }

    [data-testid="stSidebar"] {
        max-width: 85vw !important;
    }

    [data-testid="stSidebarCollapsedControl"] {
        visibility: visible !important;
        opacity: 1 !important;
    }
}

</style>

~
""", unsafe_allow_html=True)


# -------------------------------
# EMBEDDINGS
# -------------------------------

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# -------------------------------
# DEFAULT + USER PDF LOADER
# -------------------------------

def load_vectorstore(uploaded_file=None):

    all_docs = []

    # 1. Load Default PDF
    default_pdf = (
        "data/Python_DSA_ML_NLP_DeepLearning_GenerativeAI_Complete_Guide.pdf"
    )

    default_loader = PyPDFLoader(default_pdf)
    default_docs = default_loader.load()

    for doc in default_docs:
        doc.metadata["source_name"] = "Default Python Guide"

    all_docs.extend(default_docs)

    # 2. Load User Uploaded PDF
    if uploaded_file is not None:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        try:
            user_loader = PyPDFLoader(temp_path)
            user_docs = user_loader.load()

            for doc in user_docs:
                doc.metadata["source_name"] = uploaded_file.name

            all_docs.extend(user_docs)

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    # 3. Split Documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(all_docs)

    # 4. Embeddings
    embeddings = load_embeddings()

    # 5. Combined FAISS
    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vectorstore, len(all_docs), len(chunks)


# -------------------------------
# OPENROUTER MODEL
# -------------------------------

@st.cache_resource
def load_llm():

    return ChatOpenAI(
        model="openai/gpt-4o-mini",
        temperature=0,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1"
    )


# -------------------------------
# RAG FUNCTION
# -------------------------------

prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Answer using the provided PDF context.
Give clear, complete and beginner-friendly answers.

If the answer is not available in the context,
say that the information was not found in the PDF.

Context:
{context}

Question:
{question}

Answer:
""")


def ask_question(question, vectorstore, llm):

    docs = vectorstore.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        doc.page_content.replace("\x7f", "")
        for doc in docs
    )

    messages = prompt.format_messages(
        context=context,
        question=question
    )

    response = llm.invoke(messages)

    return response.content, docs


# -------------------------------
# SESSION STATE
# -------------------------------

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "current_chat" not in st.session_state:
    chat_id = str(uuid.uuid4())
    st.session_state.current_chat = chat_id
    st.session_state.chats[chat_id] = {
        "title": "New Chat",
        "messages": []
    }

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# -------------------------------
# VECTORSTORE SESSION STATE
# -------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

# -------------------------------
# SIDEBAR
# -------------------------------

with st.sidebar:

    st.markdown("## 🤖 AI Assistant")

    if st.button("＋ New Chat", use_container_width=True):

        chat_id = str(uuid.uuid4())

        st.session_state.current_chat = chat_id

        st.session_state.chats[chat_id] = {
            "title": "New Chat",
            "messages": []
        }

        st.rerun()

    st.markdown("---")

    st.caption("YOUR CHATS")

    for chat_id, chat in reversed(
        list(st.session_state.chats.items())
    ):

        if st.button(
            "💬 " + chat["title"][:28],
            key=chat_id,
            use_container_width=True
        ):
            st.session_state.current_chat = chat_id
            st.rerun()

    st.markdown("---")

    if st.button("🗑️ Clear Current Chat", use_container_width=True):

        st.session_state.chats[
            st.session_state.current_chat
        ]["messages"] = []

        st.session_state.chats[
            st.session_state.current_chat
        ]["title"] = "New Chat"

        st.rerun()

    st.caption("Powered by LangChain • FAISS • OpenRouter")

    st.markdown("---")
    st.markdown("### 📚 Knowledge Base")

    st.success("Default PDF: Active")

    uploaded_file = st.file_uploader(
        "Upload your own PDF (Optional)",
        type=["pdf"]
    )

    if st.button("🔄 Load Knowledge Base"):

        with st.spinner("Loading PDFs and creating FAISS database..."):

            try:

                vectorstore, pages, chunks = load_vectorstore(
                    uploaded_file
                )

                st.session_state.vectorstore = vectorstore

                st.session_state.pdf_name = (
                    uploaded_file.name if uploaded_file
                    else "Default PDF only"
                )

                st.session_state.messages = []

                st.success("Knowledge Base Ready!")

                st.write("Total Pages:", pages)
                st.write("Total Chunks:", chunks)

            except Exception as error:

                st.error(f"PDF Error: {error}")

    if st.session_state.get("vectorstore") is not None:

        st.info("Default PDF + User PDF loaded")


# -------------------------------
# LOAD CURRENT CHAT
# -------------------------------

current_chat = st.session_state.chats[
    st.session_state.current_chat
]

messages = current_chat["messages"]


# -------------------------------
# MAIN CHAT SCREEN
# -------------------------------

if not messages:

    st.markdown(
        '<div class="main-title">What can I help with?</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Ask anything from your PDF knowledge base.'
        '</div>',
        unsafe_allow_html=True
    )

else:

    st.markdown("### 🤖 AI Assistant")

    for message in messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("📄 Sources"):

                    for i, doc in enumerate(message["sources"], 1):

                        page = doc.metadata.get("page", "Unknown")

                        st.markdown(
                            f"**Source {i} | Page "
                            f"{page + 1 if isinstance(page, int) else page}**"
                        )

                        st.write(doc.page_content)


# -------------------------------
# LOAD RESOURCES
# -------------------------------

try:
    llm = load_llm()

except Exception as error:
    st.error(f"Initialization error: {error}")
    st.stop()


# -------------------------------
# CHAT INPUT
# -------------------------------

vectorstore = st.session_state.get("vectorstore")

question = st.chat_input(
    "Message AI Assistant...",
    disabled=(vectorstore is None)
)

if question:
    st.session_state.pending_question = question
    st.rerun()


# -------------------------------
# PROCESS QUESTION
# -------------------------------

if st.session_state.pending_question:

    question = st.session_state.pending_question
    st.session_state.pending_question = None

    current_chat = st.session_state.chats[
        st.session_state.current_chat
    ]

    vectorstore = st.session_state.get("vectorstore")

    # Save user message
    current_chat["messages"].append({
        "role": "user",
        "content": question
    })

    if current_chat["title"] == "New Chat":
        current_chat["title"] = question[:30]

    if vectorstore is None:

        current_chat["messages"].append({
            "role": "assistant",
            "content": "Please load your PDF knowledge base first."
        })

    else:

        try:

            with st.spinner("AI is thinking..."):

                llm = load_llm()

                answer, docs = ask_question(
                    question,
                    vectorstore,
                    llm
                )

                current_chat["messages"].append({
                    "role": "assistant",
                    "content": answer,
                    "sources": docs
                })

        except Exception as error:

            error_message = str(error)

            current_chat["messages"].append({
                "role": "assistant",
                "content": f"Error generating response: {error_message}"
            })

    st.rerun()
