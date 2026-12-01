Intelligent Document Question Answering System using RAG

Project Overview

An AI-powered document assistant that allows users to upload multiple PDF documents and ask questions in natural language. The system retrieves relevant information and generates context-based answers with source references.

Technologies Used

- Python
- Streamlit
- LangChain
- Retrieval-Augmented Generation (RAG)
- FAISS Vector Database
- Hugging Face Sentence Transformers
- Groq API
- NLP

Key Features

- Upload and process multiple PDF documents.
- Extract and split document text into chunks.
- Generate embeddings using Hugging Face.
- Retrieve relevant content using FAISS similarity search.
- Generate answers using a Groq language model.
- Display source references and page numbers.
- Download generated answers.
- Adjustable chunk size, overlap and source count.
- Interactive web interface.

Project Workflow

1. Upload PDF documents.
2. Extract text from the PDFs.
3. Split text into smaller chunks.
4. Generate vector embeddings.
5. Store embeddings in FAISS.
6. Retrieve relevant document sections based on the question.
7. Generate an answer using the Groq LLM.
8. Display the answer with source references.

Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Install dependencies:

pip install -r requirements.txt

Create a ".env" file and add your Groq API key:

GROQ_API_KEY=your_api_key

Run the application:

streamlit run app.py

Project Structure

Intelligent_Document_QA/
├── app.py
├── requirements.txt
├── README.md
├── .env
├── .gitignore
└── screenshots/

Future Enhancements

- Support for Word documents.
- Improved document retrieval and answer evaluation.
- Chat history management.
- Enhanced document comparison.

Author

B.Tech Electronics and Communication Engineering Student