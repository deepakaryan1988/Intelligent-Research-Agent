# Intelligent Research Agent

Welcome to the **Intelligent Research Agent**! This project is a Retrieval-Augmented Generation (RAG) application built with Python and LangChain. 

It is designed to ingest local documents (like PDFs), generate mathematical vectors (embeddings) for them, and answer user queries using natural language—all without hallucinating, by strictly relying on the provided document context.

### Currently Implemented (Milestone 1)
- **Basic RAG Pipeline**: Capable of reading a PDF document, chunking the data, vectorizing using HuggingFace's Inference API, storing in ChromaDB, and answering single-turn questions using Groq's high-speed Llama-3 API.

## Core Technologies
- **[LangChain](https://python.langchain.com/)**: The orchestration framework.
- **[Groq (Llama-3)](https://groq.com/)**: The fast LLM used for generating final answers (The "Brain").
- **[HuggingFace](https://huggingface.co/)**: Free embedding generation over the cloud (The "Librarian").
- **[ChromaDB](https://www.trychroma.com/)**: The local Vector Database for storing document chunks.

---

## 🛠 Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/deepakaryan1988/Intelligent-Research-Agent.git
   cd Intelligent-Research-Agent
   ```

2. **Create a Python Virtual Environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**
   Create a `.env` file in the root directory and add your API keys:
   ```env
   GROQ_API_KEY=your_groq_api_key
   HUGGINGFACEHUB_API_TOKEN=your_huggingface_api_token
   ```

## 🚀 Usage

### Step 1: Ingesting Data
Place any PDF inside a `sample-data/` folder in the project root. (Update the filename in `main.py` if needed). Then run the ingestion script to populate your database:
```bash
python main.py
```
*This will create a `chroma_db` folder locally containing your vectorized data.*

### Step 2: Asking Questions
Run the QA script to interact with your data in the terminal:
```bash
python ask.py
```
Type your question when prompted, and the AI will answer based solely on the ingested document!

---

## 📚 Documentation
For a deeper dive into how this system works under the hood, please refer to the [Architecture Documentation](docs/architecture.md).
