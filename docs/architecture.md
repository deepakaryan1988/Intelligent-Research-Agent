# Architecture Overview: Basic RAG

This document outlines the architecture for **Milestone 1** of the Intelligent Research Agent. 

The application utilizes the **Retrieval-Augmented Generation (RAG)** pattern. RAG solves a fundamental limitation of standard Large Language Models (LLMs): they do not know private, domain-specific, or up-to-date information. By "Retrieving" relevant text first and "Augmenting" the Prompt, we force the LLM to read the specified text to generate an answer.

The current architecture is split into two distinct pipelines: **Ingestion** and **Retrieval & Generation**.

---

## 1. The Ingestion Pipeline (`main.py`)
This process happens *once* per document. Its job is to take human-readable text and turn it into mathematical representations (vectors) that a computer can rapidly search.

### Flowchart
`Raw PDF -> Loader -> Text Chunks -> Embedding API -> Vector DB`

1. **Document Loader (`PyMuPDFLoader`)**: Reads the raw binary of a PDF file and extracts raw text.
2. **Text Splitter (`RecursiveCharacterTextSplitter`)**: Because LLMs have a hard context limit, we chop the document into arrays of strings (called "chunks"), roughly 1000 characters large, with a 200-character overlap to preserve semantic flow.
3. **Embeddings (`HuggingFaceEndpointEmbeddings`)**: The chunks are sent to a HuggingFace inference API. HuggingFace returns a "Vector" (an array of thousands of floats) representing the "meaning" of that text chunk.
4. **Vector Store (`Chroma`)**: A local database that maps the raw text chunks to their calculated vectors and stores them on the hard drive (`/chroma_db`).

---

## 2. Retrieval & QA Pipeline (`ask.py`)
This process runs every time the user asks a question via the terminal interface.

### Flowchart
`User Query -> Vector DB Search -> Top 3 Context Chunks -> Prompt Formatting -> LLM -> Answer`

1. **User Query Input**: The user inputs a native language query (e.g., "What is Deepak's job?").
2. **Semantic Search (`vectorstore.as_retriever`)**: The query itself is turned into a vector. ChromaDB calculates the mathematical "distance" between the query vector and all the stored document vectors, automatically retrieving the 3 closest (most relevant) chunks.
3. **Prompt Formatting (`PromptTemplate`)**: We use a strict prompt that binds the retrieved text to the user's question, commanding the LLM to only use the provided context.
4. **Generation (`ChatGroq`)**: The formatted prompt is sent to the high-speed Llama-3 model hosted by Groq. The LLM reads the context, synthesizes an answer, and returns it to the user.
