# 📋 AI Meeting and Dialogue Summarizer with RAG

[![HuggingFace Space](https://img.shields.io/badge/🤗%20Live%20Demo-HuggingFace-blue)](https://huggingface.co/spaces/yash2907/dialogue-meeting-summarizer)
[![Python](https://img.shields.io/badge/Python-3.11-green)](https://python.org)

An NLP system that summarizes meeting transcripts and dialogues using a fine-tuned **BART-large-CNN** model, combined with a **RAG pipeline** (FAISS + LangChain) for PDF-based question answering.

---

## ✨ Features

- 📄 **PDF Upload** — Upload any meeting/lecture PDF and ask questions from it
- ✍️ **Dialogue Summarizer** — Paste any conversation and get an abstractive summary
- 🔍 **RAG Q&A** — FAISS semantic search retrieves relevant context before answering
- 🤖 **Writer-Critic Pipeline** — flan-t5 agents self-evaluate and refine answers

---

## 🏗️ Architecture

```
PDF Upload
    ↓
PyPDFLoader → RecursiveCharacterTextSplitter → FAISS Vector Store
                                                      ↓
                                          Semantic Search (top-k chunks)
                                                      ↓
                                              BART Answer Generation
                                                      ↓
                                           Writer-Critic Refinement
                                                      ↓
                                               Final Answer
```

---

## 🎯 Model Details

| Detail | Value |
|--------|-------|
| Base Model | `facebook/bart-large-cnn` |
| Fine-tuned on | DialogSum (3,000 samples) |
| Training Epochs | 1 |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | FAISS |

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/chennayaswanth/ai-meeting-dialogue-summarizer-rag
cd ai-meeting-dialogue-summarizer-rag

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Gradio app
python app.py
```

Open your browser at `http://localhost:7860`

---

## 📁 Project Structure

```
ai-meeting-dialogue-summarizer-rag/
│
├── app.py               ← Gradio app (summarizer + RAG Q&A)
├── train.py             ← BART fine-tuning script (Google Colab)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔑 Key Engineering Details

- **Fine-tuned BART** on 3,000 DialogSum conversation samples for 1 epoch on Colab GPU
- **FAISS** vector store with HuggingFace embeddings for semantic PDF retrieval
- **Writer-Critic multi-agent pipeline** using flan-t5 models to iteratively refine answers
- Switched from OpenAI embeddings to HuggingFace (no API cost)

---

## 🛠️ Tech Stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `LangChain` · `FAISS` · `Gradio` · `Google Colab`

---

## 👤 Author

**Yaswanth Chenna**
[![LinkedIn](https://img.shields.io/badge/LinkedIn-chennayaswanth-blue)](https://linkedin.com/in/chennayaswanth)
[![GitHub](https://img.shields.io/badge/GitHub-chennayaswanth-black)](https://github.com/chennayaswanth)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-yash2907-yellow)](https://huggingface.co/yash2907)
