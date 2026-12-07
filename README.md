# 📄 PDF RAG Chatbot – AI-Powered Document Assistant

An AI-powered PDF Chatbot built using **LangChain, FAISS, Hugging Face Embeddings, OpenRouter LLM, and Streamlit**. It allows users to upload PDF documents and ask questions in natural language. The chatbot retrieves relevant information from documents and generates context-aware answers using Retrieval-Augmented Generation (RAG).

## 🚀 Project Overview

This project demonstrates how to build a Retrieval-Augmented Generation (RAG) application that can understand PDF documents and answer user questions based on their content.

Instead of relying only on the LLM's pre-trained knowledge, the system retrieves relevant text chunks from the uploaded PDF and provides them as context to the language model.

## ✨ Features

- 📤 Upload PDF documents dynamically.
- 📚 Load and process PDF documents.
- ✂️ Split documents into smaller text chunks.
- 🧠 Generate embeddings using Hugging Face.
- 🔍 Perform semantic similarity search using FAISS.
- 🤖 Generate contextual answers using OpenRouter LLM.
- 💬 ChatGPT-style conversational interface using Streamlit.
- 📖 Display relevant source documents for answers.
- 🔐 Secure API key management using environment variables.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline and LLM integration |
| PyPDFLoader | PDF document loading |
| RecursiveCharacterTextSplitter | Text chunking |
| Hugging Face | Text embeddings |
| FAISS | Vector database and similarity search |
| OpenRouter | LLM API integration |
| Streamlit | Web-based chatbot interface |
| dotenv | Environment variable management |

## 🏗️ RAG Architecture

```text
          PDF Document
                |
                v
         PDF Document Loader
                |
                v
          Text Extraction
                |
                v
          Text Splitter
                |
                v
       Hugging Face Embeddings
                |
                v
          FAISS Vector Store
                |
                v
         User Question
                |
                v
       Similarity Search
                |
                v
       Relevant PDF Chunks
                |
                v
       Context + User Query
                |
                v
          OpenRouter LLM
                |
                v
         Generated Answer
                |
                v
          Streamlit UI
```

## 📂 Project Structure

```text
pdf-rag-chatbot/
│
├── app.py
├── chatbot.ipynb
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
│
└── data/
    └── Python_DSA_ML_NLP_DeepLearning_GenerativeAI_Complete_Guide.pdf
```

*Note: The folder structure may vary depending on your local project setup.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/nbamrara0/pdf-rag-chatbot.git
```

### 2. Navigate to Project Directory

```bash
cd pdf-rag-chatbot
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the root directory.

```env
OPENROUTER_API_KEY=your_openrouter_api_key
LANGCHAIN_API_KEY=your_langsmith_api_key
```

Add your actual API keys locally. Never upload the `.env` file to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🧠 How It Works

1. **PDF Loading:** The application loads the default PDF and any user-uploaded PDF.
2. **Text Extraction:** PDF content is extracted using PyPDFLoader.
3. **Text Chunking:** Documents are divided into smaller chunks using RecursiveCharacterTextSplitter.
4. **Embedding Generation:** Hugging Face converts text chunks into numerical vector representations.
5. **Vector Storage:** FAISS stores the embeddings for efficient similarity search.
6. **Question Retrieval:** When a user asks a question, the system retrieves the most relevant chunks.
7. **LLM Response:** Retrieved context is passed to the OpenRouter language model to generate an answer.

## 🔑 Environment Variables

| Variable | Description |
|---|---|
| OPENROUTER_API_KEY | API key for OpenRouter LLM |
| LANGCHAIN_API_KEY | API key for LangSmith tracing, if enabled |

## 🎯 Learning Outcomes

Through this project, I gained practical experience with:

- Retrieval-Augmented Generation (RAG).
- LangChain document loaders and text splitters.
- Text embeddings and semantic search.
- FAISS vector database.
- LLM API integration.
- Prompt engineering and context-based question answering.
- Building interactive AI applications using Streamlit.

## 🔮 Future Improvements

- Support for multiple PDF documents.
- Conversation memory.
- RAG evaluation using retrieval and answer-quality metrics.
- Improved document retrieval and reranking.
- Chat history persistence.
- Cloud deployment.

## 👨‍💻 Author

**Naveen Chandra Bamrara**

Aspiring AI/ML Engineer | Python Developer

GitHub: https://github.com/nbamrara0

---

⭐ If you find this project useful, feel free to star the repository!
