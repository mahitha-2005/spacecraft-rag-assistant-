import json
import re
import faiss
import numpy as np
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# -----------------------------
# Load and clean manual chunks
# -----------------------------
with open("manuals_chunks.json", "r", encoding="utf-8") as f:
    raw_chunks = json.load(f)

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", "", text)
    return text.strip()

docs = [{"text": clean_text(c), "source": "manuals_chunks.json"} for c in raw_chunks]
print(f"Loaded {len(docs)} manual chunks")

# -----------------------------
# Load embedding model
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
embedder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

# -----------------------------
# Create embeddings
# -----------------------------
batch_size = 32
embeddings = []

for i in tqdm(range(0, len(docs), batch_size), desc="Encoding manuals"):
    batch = [d["text"] for d in docs[i:i+batch_size]]
    emb = embedder.encode(batch, convert_to_numpy=True, device=device)
    embeddings.append(emb)

embeddings = np.vstack(embeddings).astype("float32")

# -----------------------------
# Build FAISS index
# -----------------------------
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)
print("FAISS index built with", index.ntotal, "vectors")

# -----------------------------
# Semantic retrieval
# -----------------------------
def search(query, k=3):
    q_vec = embedder.encode([query], convert_to_numpy=True, device=device).astype("float32")
    D, I = index.search(q_vec, k)
    return [docs[i] for i in I[0]]

# -----------------------------
# Prompt construction
# -----------------------------
def build_prompt(question, chunks):
    prompt = (
        "You are a safety-first spacecraft assistant.\n"
        "Use ONLY the provided manual excerpts.\n"
        "If unsure, say: 'I don't know — consult ground control.'\n\n"
        "MANUAL EXCERPTS:\n"
    )
    for i, c in enumerate(chunks, 1):
        prompt += f"[{i}] {c['text']}\n\n"

    prompt += f"QUESTION:\n{question}\n\nAnswer with numbered steps."
    return prompt

# -----------------------------
# Load LLM
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base").to(device)

def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
    output = model.generate(inputs.input_ids, max_new_tokens=200)
    return tokenizer.decode(output[0], skip_special_tokens=True)

# -----------------------------
# Demo query
# -----------------------------
query = "What are the backup steps if the spacecraft power bus fails?"
retrieved = search(query, k=3)
prompt = build_prompt(query, retrieved)
answer = generate_answer(prompt)

print("\nQUERY:", query)
print("\nANSWER:\n", answer)
