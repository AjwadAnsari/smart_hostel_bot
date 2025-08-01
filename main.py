# from fastapi import FastAPI, Request, Form
# from fastapi.responses import PlainTextResponse
# from pydantic import BaseModel
# import sqlite3
# import subprocess
# import re
# from gpt4all import GPT4All


# app = FastAPI()

# # === Load GPT4All Model ===
# model = GPT4All("mistral-7b-openorca.Q4_0.gguf")

# # === Caching System ===
# def init_cache():
#     conn = sqlite3.connect("query_cache.db")
#     conn.execute("CREATE TABLE IF NOT EXISTS cache (query TEXT PRIMARY KEY, answer TEXT)")
#     return conn

# def get_cached_answer(conn, query):
#     cur = conn.cursor()
#     cur.execute("SELECT answer FROM cache WHERE query=?", (query,))
#     row = cur.fetchone()
#     return row[0] if row else None

# def cache_answer(conn, query, answer):
#     conn.execute("INSERT OR REPLACE INTO cache (query, answer) VALUES (?, ?)", (query, answer))
#     conn.commit()

# cache_conn = init_cache()

# # === Main Query Function ===
# def ask_query(user_query: str) -> str:
#     # Check Cache
#     cached = get_cached_answer(cache_conn, user_query)
#     if cached:
#         return cached

#     # Get raw answer from GPT4All
#     system_prompt = "You are a helpful assistant. Answer very professionally and politely."
#     raw_answer = model.generate(user_query, prompt=system_prompt)

#     # Polish using prompt
#     polish_prompt = f"Polish and improve this answer to sound professional and friendly:\n\n{raw_answer}"
#     polished_answer = model.generate(polish_prompt)

#     # Save to cache
#     cache_answer(cache_conn, user_query, polished_answer)
#     return polished_answer

# # === FastAPI Route for Twilio WhatsApp Webhook ===
# @app.post("/webhook")
# async def whatsapp_webhook(request: Request):
#     data = await request.form()
#     incoming_msg = data.get('Body', '').strip()
#     sender = data.get('From', '')

#     print(f"Received from {sender}: {incoming_msg}")

#     # Example static response
#     # Get dynamic response from the GPT model
#     response_text = ask_query(incoming_msg)


#     twiml_response = f"""<?xml version="1.0" encoding="UTF-8"?>
# <Response>
#     <Message>{response_text}</Message>
# </Response>"""
    
#     return PlainTextResponse(content=twiml_response, media_type="application/xml")



from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import fitz  # PyMuPDF
from gpt4all import GPT4All
import sqlite3
import os

app = FastAPI()

# === Load PDF and Split into Chunks ===
def load_pdf_chunks(path):
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += page.get_text()
    chunks = [text[i:i+500] for i in range(0, len(text), 500)]
    return chunks

# === Embedding Chunks ===
def embed_chunks(chunks, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(chunks)
    return model, embeddings

# === Build Vector Store ===
def build_index(embeddings):
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index

# === Retrieve Relevant Chunks ===
def get_top_chunks(query, embedder, index, chunks, k=3):
    query_embedding = embedder.encode([query])
    _, indices = index.search(np.array(query_embedding), k)
    return [chunks[i] for i in indices[0]]

# === GPT4All Answer Generation ===
def generate_answer(model, query, top_chunks):
    context = "\n\n".join(top_chunks)
    prompt = f"""You are a helpful assistant. Based on the following context, answer the user's question.

Context:
{context}

Question: {query}
Answer:"""
    return model.generate(prompt, max_tokens=200).strip()

# === Polishing Answer ===
def polish_answer(model, answer):
    prompt = f"Paraphrase this answer in a polished, professional tone:\n\n{answer}"
    return model.generate(prompt, max_tokens=200).strip()

# === Caching ===
def init_cache():
    conn = sqlite3.connect("query_cache.db")
    conn.execute("CREATE TABLE IF NOT EXISTS cache (query TEXT PRIMARY KEY, answer TEXT)")
    return conn

def get_cached_answer(conn, query):
    cur = conn.cursor()
    cur.execute("SELECT answer FROM cache WHERE query=?", (query,))
    row = cur.fetchone()
    return row[0] if row else None

def cache_answer(conn, query, answer):
    conn.execute("INSERT OR REPLACE INTO cache (query, answer) VALUES (?, ?)", (query, answer))
    conn.commit()

# === Main QA Function ===
# def ask_query(query, model, embedder, index, chunks, conn):
#     cached = get_cached_answer(conn, query)
#     if cached:
#         return f"(Cached)\n{cached}"
#     top_chunks = get_top_chunks(query, embedder, index, chunks)
#     raw_answer = generate_answer(model, query, top_chunks)
#     cache_answer(conn, query, raw_answer)
#     polished = polish_answer(model, raw_answer)
#     return polished

def ask_query(query, model, embedder, index, chunks, conn):
    cached = get_cached_answer(conn, query)
    if cached:
        return f"(Cached)\n{cached}"

    top_chunks = get_top_chunks(query, embedder, index, chunks)

    # Fallback if no chunks found
    if not top_chunks:
        return "Sorry, I couldn't find anything relevant in the hostel manual."

    raw_answer = generate_answer(model, query, top_chunks)

    # Fallback if answer is empty
    if not raw_answer or raw_answer.strip() == "":
        return "Sorry, I couldn't find anything relevant in the hostel manual."

    cache_answer(conn, query, raw_answer)
    polished = polish_answer(model, raw_answer)
    return polished



# === Load Resources on Startup ===
pdf_path = "Mumbai.pdf"
if not os.path.exists(pdf_path):
    raise FileNotFoundError("PDF file not found!")

print("🔄 Loading and processing PDF...")
chunks = load_pdf_chunks(pdf_path)
embedder, embeddings = embed_chunks(chunks)
index = build_index(np.array(embeddings))
conn = init_cache()
model = GPT4All("mistral-7b-instruct-v0.1.Q4_0.gguf")  # your local GGUF model

# === WhatsApp Webhook ===
@app.post("/webhook")
async def whatsapp_webhook(request: Request):
    form_data = await request.form()
    incoming_msg = form_data.get('Body', '').strip()
    sender = form_data.get('From', '')

    print(f"📩 Message from {sender}: {incoming_msg}")

    # Use global objects loaded earlier
    response_text = ask_query(incoming_msg, model, embedder, index, chunks, conn)

    # Twilio expects XML response
    twiml_response = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Message>{response_text}</Message>
</Response>"""

    return PlainTextResponse(content=twiml_response, media_type="application/xml")

# @app.post("/webhook")
# async def whatsapp_webhook(request: Request):
#     form_data = await request.form()
#     incoming_msg = form_data.get('Body', '').strip()
#     sender = form_data.get('From', '')

#     print(f"📩 Message from {sender}: {incoming_msg}")

#     greetings = ["hi", "hello", "hey", "hii", "hiii"]

#     if incoming_msg.lower() in greetings:
#         response_text = (
#             "Hello! 👋 I'm your smart hostel assistant. You can ask me things like:\n\n"
#             "• Can I go for a night out?\n"
#             "• Are mess charges included?\n"
#             "• How far is the hostel from campus?\n\n"
#             "Ask away!"
#         )
#     else:
#         response_text = ask_query(incoming_msg, model, embedder, index, chunks, conn)

#     twiml_response = f"""<?xml version="1.0" encoding="UTF-8"?>
# <Response>
#     <Message>{response_text}</Message>
# </Response>"""

#     return PlainTextResponse(content=twiml_response, media_type="application/xml")