import os
from dotenv import load_dotenv

# Load our API keys from the .env file
load_dotenv()

# Langchain tool imports
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import Chroma

print("1. Loading PDF...")
# Load the PDF. In PHP, this is like reading a file's contents, but this tool parses PDF structure!
loader = PyMuPDFLoader("sample-data/Deepak-Kumar-multi-cloud-architect.pdf")
docs = loader.load()
print(f"Loaded {len(docs)} pages.")

print("2. Splitting into chunks...")
# We split the text into chunks of 1000 characters. 
# The 200 overlap means chunk 2 starts slightly before chunk 1 ends (preserves context).
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks.")

print("3. Connecting to the 'Librarian' (HuggingFace Embeddings)...")
# We specify a free model on HuggingFace that specializes in creating vectors
embeddings_model = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

print("4. Storing in Vector DB (ChromaDB)... This might take a few seconds.")
# This creates a folder called chroma_db, calculates all embeddings via API, and saves them locally.
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings_model,
    persist_directory="./chroma_db"
)

print("✅ Ingestion Complete! Your database is ready.")
