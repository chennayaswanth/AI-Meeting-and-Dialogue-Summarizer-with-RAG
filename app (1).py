import gradio as gr
import torch
from transformers import BartTokenizer, BartForConditionalGeneration
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import tempfile
import os

# -------------------------------------------------------
# Load fine-tuned BART model from HuggingFace Hub
# -------------------------------------------------------
MODEL_NAME = "yash2907/bart-dialogsum-finetuned"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)
model = BartForConditionalGeneration.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

# Embeddings for RAG
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Global vectorstore
vectorstore = None


# -------------------------------------------------------
# Helper Functions
# -------------------------------------------------------
def summarize_text(text: str) -> str:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    ).to(device)

    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=150,
            min_length=30,
            num_beams=4,
            early_stopping=True
        )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def build_vectorstore(pdf_path: str):
    global vectorstore
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return len(chunks)


def answer_question(question: str) -> str:
    if vectorstore is None:
        return "Please upload a PDF first."
    docs = vectorstore.similarity_search(question, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])
    return context


# -------------------------------------------------------
# Gradio Functions
# -------------------------------------------------------
def process_pdf(pdf_file):
    if pdf_file is None:
        return "Please upload a PDF file."
    chunks = build_vectorstore(pdf_file.name)
    return f"✅ PDF processed successfully! Created {chunks} text chunks. You can now ask questions."


def ask_question(question):
    if not question.strip():
        return "Please enter a question."
    return answer_question(question)


def summarize_dialogue(text):
    if not text.strip():
        return "Please enter some text to summarize."
    return summarize_text(text)


# -------------------------------------------------------
# Gradio Interface
# -------------------------------------------------------
with gr.Blocks(theme=gr.themes.Soft(), title="AI Meeting Summarizer") as demo:

    gr.Markdown("""
    # 📋 AI Meeting and Dialogue Summarizer with RAG
    Fine-tuned **BART-large-CNN** on DialogSum dataset for abstractive summarization.
    Upload a PDF meeting transcript and ask questions using **RAG + FAISS**.
    """)

    with gr.Tab("📄 PDF Question Answering (RAG)"):
        pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
        pdf_status = gr.Textbox(label="Status", interactive=False)
        pdf_input.change(fn=process_pdf, inputs=pdf_input, outputs=pdf_status)

        question_input = gr.Textbox(
            label="Ask a question about the PDF", placeholder="e.g. What is the job role?"
        )
        answer_output = gr.Textbox(label="Answer", lines=5)
        ask_btn = gr.Button("Ask", variant="primary")
        ask_btn.click(fn=ask_question, inputs=question_input, outputs=answer_output)

    with gr.Tab("✍️ Dialogue Summarizer"):
        dialogue_input = gr.Textbox(
            label="Paste dialogue or meeting transcript",
            placeholder="Paste your meeting text here...",
            lines=10
        )
        summary_output = gr.Textbox(label="Summary", lines=5)
        summarize_btn = gr.Button("Summarize", variant="primary")
        summarize_btn.click(
            fn=summarize_dialogue,
            inputs=dialogue_input,
            outputs=summary_output
        )

if __name__ == "__main__":
    demo.launch()
