# RAG Document Q&A using LangChain, Groq, FAISS, and Hugging Face

This project is a **Retrieval-Augmented Generation (RAG)** application built using **Streamlit**, **LangChain**, **Groq LLM**, **FAISS**, and **Hugging Face embeddings**.

It allows users to ask questions from PDF research papers and get context-aware answers.

---

## Features

* Load multiple PDF files from a directory
* Split documents into chunks
* Generate embeddings using Hugging Face models
* Store embeddings in FAISS vector database
* Retrieve relevant chunks based on user queries
* Generate accurate answers using Groq LLM
* View retrieved document chunks for similarity inspection

---

## Tech Stack

* Python
* Streamlit
* LangChain
* Groq API
* Hugging Face Embeddings
* FAISS
* PyPDF

---

## Project Structure

```bash
RAG_DocumentQ&A/
│── app.py
│── .env
│── requirements.txt
│── Research_Papers/
│   ├── Attention.pdf
│   ├── LLM.pdf
│── venv/
```

---

## Installation

### Clone the repository

```bash
git clone <https://github.com/Bedant03/RAG-Document-Q-A-CHATBOT.git>
cd RAG_DocumentQ&A
```

### Create virtual environment

Using Conda:

```bash
conda create -p venv python=3.12 -y
conda activate ./venv
```

---

## Install dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install streamlit
pip install langchain
pip install langchain-groq
pip install langchain-huggingface
pip install langchain-community
pip install sentence-transformers
pip install faiss-cpu
pip install pypdf
pip install python-dotenv
pip install torch torchvision
pip install certifi
```

---

## Environment Variables

Create a `.env` file in the root directory:

```env
groq_api_key=your_groq_api_key
```

---

## Run the application

```bash
streamlit run app.py
```

---

## How it Works

### Step 1: Document Loading

Loads all PDFs from the `Research_Papers` folder.

### Step 2: Chunking

Splits documents into smaller chunks for better retrieval.

### Step 3: Embedding Generation

Uses:

`sentence-transformers/all-MiniLM-L6-v2`

to convert chunks into vector embeddings.

### Step 4: Vector Storage

Stores embeddings inside FAISS.

### Step 5: Retrieval

Fetches top relevant chunks based on user query.

### Step 6: LLM Response Generation

Uses Groq’s `llama-3.1-8b-instant` model to answer based on retrieved context.

---

## RAG Pipeline

```text
PDF Documents
    ↓
Text Splitter
    ↓
Chunked Documents
    ↓
Hugging Face Embeddings
    ↓
FAISS Vector Store
    ↓
Retriever
    ↓
Groq LLM
    ↓
Final Answer
```

---

## Example Use Case

Input:

```text
What is Attention Mechanism?
```

Output:

```text
Attention mechanism allows models to focus on important parts of input while processing sequence data.
```

---

## Future Improvements

* Add file upload support
* Use ChromaDB instead of FAISS
* Add conversational memory
* Deploy on Streamlit Cloud
* Add support for multiple LLM providers

---

## Author

Bedant Behera
