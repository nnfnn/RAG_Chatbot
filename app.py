import os
import streamlit as st
from dotenv import load_dotenv
from utils.pdf_loader import load_pdf
from utils.text_splitter import split_documents
from utils.embeddings import get_embedding_model
from utils.vector_store import create_vector_store
from utils.retriever import get_retriever
from utils.llm import load_llm

load_dotenv()

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")

st.title(" RAG Chatbot using Gemini")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None:

    os.makedirs("data", exist_ok=True)

    pdf_path = os.path.join("data", uploaded_file.name)

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully!")

    with st.spinner("Processing PDF..."):

        documents = load_pdf(pdf_path)
        chunks = split_documents(documents)

        embedding = get_embedding_model()

        vector_db = create_vector_store(chunks, embedding)

        retriever = get_retriever(vector_db)

        llm = load_llm()

    st.success("PDF processed successfully!")

    question = st.text_input("Ask a question about the PDF")

    if question:

        docs = retriever.invoke(question)

        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""
You are an AI assistant.

Answer the question only using the context below.

Context:
{context}

Question:
{question}

Answer:
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")

        st.write(response.content)