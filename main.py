import os
import time
import ollama
import chromadb
import pymupdf4llm  # Replaces PyPDF
from tqdm import tqdm

print("0. Booting local AI engine...")
# Subprocess block removed to prevent Windows VRAM memory collisions.
# Ensure Ollama is running in your system tray before executing.

# Initialize persistent storage
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="stat_medevac_protocols")

# Skip parsing if vectors are already cached
if collection.count() == 0:
    print("1. Reading the STAT MedEvac Protocols (Extracting Tables as Markdown)...")
    try:
        # pymupdf4llm converts the PDF layout, including tables, directly into Markdown
        raw_text = pymupdf4llm.to_markdown("STAT MedEvac Critical Care Protocols_DRAFT2026-03-02.pdf")
    except FileNotFoundError:
        print("ERROR: 'STAT MedEvac Critical Care Protocols_DRAFT2026-03-02.pdf' not found.")
        exit()

    print("2. Chunking the text...")
    def chunk_text(text, chunk_size=1000, overlap=200):
        chunks = []
        start = 0
        while start < len(text):
            chunks.append(text[start:start + chunk_size])
            start += (chunk_size - overlap)
        return chunks

    chunks = chunk_text(raw_text)

    print("3. Building Local Vector Database (This will only happen once)...")
    for i, chunk in enumerate(tqdm(chunks, desc="Embedding Protocols", unit="chunk")):
        response = ollama.embeddings(model="nomic-embed-text", prompt=chunk, keep_alive=0)
        collection.add(
            ids=[str(i)],
            embeddings=[response["embedding"]],
            documents=[chunk]
        )
else:
    print("Existing database found. Loading instantly...")

print("\n" + "="*50)
print("SYSTEM READY. You can now submit multiple queries.")
print("Type 'exit' or 'quit' to shut down the application.")
print("="*50)

while True:
    medic_query = input("\nParamedic Query: ")
    
    if medic_query.lower().strip() in ['exit', 'quit']:
        print("Shutting down the EMS clinical assistant...")
        break
        
    if not medic_query.strip():
        continue
        
    print("Searching protocols...")
    
    # Map the paramedic's query using the embedding model
    query_embed = ollama.embeddings(
        model="nomic-embed-text", 
        prompt=medic_query, 
        keep_alive=0
    )["embedding"]
    
    results = collection.query(query_embeddings=[query_embed], n_results=3)
    retrieved_context = "\n".join(results['documents'][0])

    # Using the chat format to prevent Llama 3.2 from endlessly looping
    messages = [
        {
            "role": "system",
            "content": (
                "You are an EMS clinical assistant.\n"
                "Answer the query using ONLY the provided protocol context.\n"
                "If the answer is not in the text, state 'Protocol not found.'\n"
                "At the end of each response, cite the specific section of the protocol you used to make your decision. "
                "Note that page numbers are on the bottom of the page.\n"
                "Keep responses brief and to the point.\n"
                "Ensure you look through the entire protocol to find an answer, as multiple answers may be in seperate sections of the protocol"
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{retrieved_context}\n\nParamedic Query: {medic_query}"
        }
    ]

    print("Generating response...\n")
    print("--- AI Response ---")
    
    start_time = time.perf_counter()
    
    # ollama.chat() automatically applies the necessary structural tags
    stream = ollama.chat(
        model="llama3.2", 
        messages=messages, 
        keep_alive=0,
        stream=True,
        options={
            "temperature": 0.0,
            "num_predict": 250
        }
    )
    
    for chunk in stream:
        print(chunk['message']['content'], end='', flush=True)
        
    end_time = time.perf_counter()
    generation_time = end_time - start_time
    
    # Print the calculated latency to the terminal
    print(f"\n\n[Response generated in {generation_time:.2f} seconds]\n")