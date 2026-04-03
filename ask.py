import os
from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

# 1. Connect to our "Librarian" & Database again
print("Connecting to database...")
embeddings_model = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)
# Notice we don't load the PDF again. We just point to our existing folder!
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings_model)

# Make it a 'Retriever' (it will fetch the top 3 most relevant chunks)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 2. Setup our "Brain" (The LLM)
# We are using Groq's insanely fast "Llama 3" model
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0, # Temperature 0 means "be factual, don't be creative"
    api_key=os.getenv("GROQ_API_KEY")
)

# 3. Create the "Blade Template" (Prompt Template)
template = """
You are a highly intelligent assistant. Use the following context (which is extracted from Deepak's resume) to answer the question.
If the answer is not in the context, just say "I don't know based on the provided document". Do NOT make things up.

Context: {context}

Question: {question}

Answer:"""

prompt = PromptTemplate(template=template, input_variables=["context", "question"])

# 4. Create an interactive Terminal Chat Loop
print("\n--- Deepak's Resume AI ---")
print("Type 'exit' or 'quit' to close.")

while True:
    user_question = input("\nAsk a question: ")
    if user_question.lower() in ['exit', 'quit']:
        print("Goodbye!")
        break
        
    if not user_question:
        continue
        
    print("Thinking...")
    
    # Step A: Get the chunks from the database
    relevant_chunks = retriever.invoke(user_question)
    
    # Combine the text from those chunks into one big string
    context_text = "\n\n".join([chunk.page_content for chunk in relevant_chunks])
    
    # Step B: Format the prompt with our context and question
    formatted_prompt = prompt.format(context=context_text, question=user_question)
    
    # Step C: Send to Groq
    response = llm.invoke(formatted_prompt)
    
    # Print the AI's response!
    print(f"\n🤖 Answer: {response.content}")
