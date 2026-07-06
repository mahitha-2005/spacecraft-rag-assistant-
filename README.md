# 🚀 Spacecraft Safety Assistant – RAG Prototype

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline for a spacecraft safety assistant.
The system retrieves relevant spacecraft manual excerpts using **FAISS vector search** and generates
safe, step-by-step guidance using a **lightweight local language model**.

> ⚠️ This is a research prototype using publicly available / provided manual text.
> No real spacecraft data or live sensors are used.

---

## 🔍 Features

- Text cleaning and preprocessing of spacecraft manuals
- Semantic embeddings using Sentence-Transformers
- FAISS-based vector search (top-k relevant chunks)
- Prompt construction with retrieved context
- Local LLM inference using Flan-T5
- Safety-aware fallback: returns *“I don't know — consult ground control”* when unsure

---

## 🧠 Technologies Used

- **FAISS** – Fast vector similarity search
- **Sentence-Transformers (all-mpnet-base-v2)** – Text embeddings
- **Hugging Face Transformers** – Local LLM (Flan-T5)
- **PyTorch** – Model execution
- **Python** – Core pipeline

---

## 🧪 Example Query

What are the backup steps if the spacecraft power bus fails?


### Output:


I don't know — consult ground control.


This behavior is intentional and demonstrates **safe refusal** when the retrieved manuals
do not contain a clear, verified procedure.

---

## 📁 Project Structure



├── main.py # RAG pipeline implementation
├── manuals_chunks.json # Manual text chunks (provided dataset)
├── requirements.txt
└── README.md


---

## 👩‍💻 Author

**Chandrika**  
Role: RAG Pipeline & FAISS Index Implementation  
(Semantic search, embeddings, retrieval, prompt engineering, safety handling)

---

## 📌 Note

This repository focuses on **information retrieval and safety-aware AI reasoning**.
Future work includes telemetry integration and real-time UI.
