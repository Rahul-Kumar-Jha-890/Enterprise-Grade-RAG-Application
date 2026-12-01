# Advanced RAG Assistant – Local Document Q&A using Ollama

An end-to-end Retrieval-Augmented Generation (RAG) application that allows users to upload documents and ask questions about their contents using locally running Large Language Models.

Built using **LangChain, FAISS, BM25, Ollama, and Streamlit**, this project implements a hybrid retrieval pipeline with parent-child chunking, multi-query retrieval, Reciprocal Rank Fusion, reranking, and context refinement.

The application runs locally using Ollama, without requiring paid LLM or embedding APIs.

## Features

- **Multi-format Document Ingestion:** Supports PDF, DOCX, and TXT documents.
- **Parent-Child Chunking:** Splits documents into smaller child chunks for retrieval while preserving larger parent chunks for contextual responses.
- **Hybrid Retrieval:** Combines semantic vector search using FAISS with keyword-based retrieval using BM25.
- **Multi-Query Retrieval:** Generates alternative search queries to improve document retrieval.
- **Reciprocal Rank Fusion (RRF):** Combines results from multiple retrieval methods into a unified ranking.
- **Document Reranking:** Uses a lightweight keyword-based reranker to prioritize relevant documents.
- **Context Refinement:** Filters low-scoring documents and applies a context budget before sending information to the LLM.
- **Conversational Memory:** Maintains recent conversation history for follow-up questions.
- **Source Attribution:** Displays source document names alongside generated answers.
- **Relevance-Based Refusal:** Returns an information-not-found response when retrieved documents fail the configured relevance threshold.
- **Local LLM Inference:** Uses Ollama to run the language model and embedding model locally.

## Architecture

```text
                User
                 |
                 v
          Streamlit Interface
                 |
                 v
          Document Upload
                 |
                 v
         Document Ingestion
                 |
                 v
          Text Extraction
                 |
                 v
         Parent-Child Chunking
                 |
           +-----+-----+
           |           |
           v           v
       Parent Chunks  Child Chunks
           |           |
           |           v
           |      Embeddings
           |           |
           |           v
           |      FAISS Index
           |           |
           v           |
       Document Store  |
                       |
User Question           |
      |                |
      v                |
Multi-Query Generation |
      |                |
      v                |
 Hybrid Retrieval <----+
 (FAISS + BM25)
      |
      v
Reciprocal Rank Fusion
      |
      v
Parent Document Recovery
      |
      v
Document Reranking
      |
      v
Context Refinement
      |
      v
Relevance Filtering
      |
      v
   Ollama LLM
      |
      v
 Answer + Sources
      |
      v
 Streamlit Interface
```

## Tech Stack

| Component            | Technology                    |
| -------------------- | ----------------------------- |
| Programming Language | Python 3.12                   |
| LLM                  | Qwen 2.5 1.5B                 |
| Embedding Model      | Nomic Embed Text              |
| LLM Runtime          | Ollama                        |
| RAG Framework        | LangChain                     |
| Vector Database      | FAISS                         |
| Keyword Retrieval    | BM25                          |
| Retrieval Fusion     | Reciprocal Rank Fusion        |
| Reranking            | Custom Keyword-Based Reranker |
| Frontend             | Streamlit                     |
| Document Processing  | PyPDF, Docx2txt, TextLoader   |

## Project Structure

```text
RAG/
│
├── app.py
├── config.py
├── llm_client.py
├── requirements.txt
├── .env.example
├── .gitignore
│
├── src/
│   ├── ingestion.py
│   ├── chunking.py
│   ├── indexing.py
│   ├── retrieval.py
│   ├── reranking.py
│   ├── refinement.py
│   ├── rag_pipeline.py
│   └── memory.py
│
├── data/
│   └── documents/
│
└── vectorstore/
    ├── faiss/
    └── doc_store.json
```

## Application Screenshots

### Main Interface
![Main Interface](screenshots/app-interface.png)

### Document Upload
![RAG_Pipeline](screenshots/RAG_PIPELINE.png)

### Question Answering with Sources
![Answer with Sources](screenshots/answer_with_source.png)



## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Rahul-Kumar-Jha-890/Enterprise-Grade-RAG-Application.git

cd Enterprise-Grade-RAG-Application
```

### 2. Create a virtual environment

```bash
python -m venv .venv

.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Download and install Ollama:

[https://ollama.com/download](https://ollama.com/download)

### 5. Download the required models

Run the following commands:

```bash
ollama pull qwen2.5:1.5b

ollama pull nomic-embed-text
```

Ensure Ollama is running locally.

### 6. Configure environment variables

Create a `.env` file in the project root.

```env
OLLAMA_BASE_URL=http://localhost:11434

OLLAMA_CHAT_MODEL=qwen2.5:1.5b

OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

No OpenAI API key is required.

### 7. Run the application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit, usually:

```text
http://localhost:8501
```

## How to Use

1. Open the Streamlit application.
2. Upload PDF, DOCX, or TXT documents.
3. Save the uploaded documents.
4. Build the vector database.
5. Enter questions related to your uploaded documents.
6. Receive generated answers with source references.
7. Ask follow-up questions using conversational memory.

## Retrieval Pipeline

The application follows a multi-stage retrieval process:

1. **Query Generation:** Generates alternative versions of the original question.
2. **Hybrid Search:** Retrieves documents using FAISS semantic search and BM25 keyword search.
3. **Reciprocal Rank Fusion:** Combines rankings from both retrieval methods.
4. **Parent Recovery:** Retrieves the original parent chunks corresponding to matching child chunks.
5. **Reranking:** Scores retrieved documents using keyword coverage and repetition.
6. **Context Refinement:** Removes low-scoring documents and limits the context size.
7. **Answer Generation:** Sends the refined context to the local LLM to generate an answer.

## Configuration

The application supports configurable retrieval and context parameters through its configuration and environment settings.

Examples include:

- Parent and child chunk sizes
- Chunk overlap
- Number of generated query variants
- Vector retrieval top-K
- BM25 retrieval top-K
- Hybrid retrieval top-K
- Reranking top-K
- Minimum reranking score
- Maximum context size
- Conversation memory window

## Design Considerations

- Local inference reduces dependence on external LLM APIs.
- Hybrid retrieval combines semantic similarity with keyword matching.
- Parent-child chunking balances retrieval precision and contextual completeness.
- Relevance filtering helps prevent unrelated retrieved content from being passed to the LLM.
- The application is designed to run on CPU-based systems using lightweight local models.

## Future Improvements

- Implement cross-encoder-based reranking.
- Add automated evaluation using retrieval and answer-quality metrics.
- Improve relevance detection using semantic similarity and evidence verification.
- Add support for additional vector databases.
- Implement persistent conversational memory.
- Add document-level access controls and metadata filtering.

## Limitations

- Answer quality depends on document quality, retrieval performance, and the selected LLM.
- The lightweight keyword-based reranker may not understand semantic relevance as effectively as a cross-encoder.
- Relevance filtering is heuristic and does not guarantee that every generated claim is fully supported by its cited source.
- Local inference performance depends on available hardware and model size.

## License

This project is intended for educational and portfolio purposes.


