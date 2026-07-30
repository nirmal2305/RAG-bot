import os
import tempfile
import streamlit as st
from google.genai import types


from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

load_dotenv()

st.title("PDF RAG Chatbot")

uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

if uploaded_file:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(uploaded_file.read())
        pdf_path = f.name

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(docs)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2",
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    retriever = vector_db.as_retriever(
        search_kwargs={"k":4}
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        temperature=0,
        max_output_tokens=1024,          
        top_p=0.95,                      
        top_k=40,                        
        max_retries=3,                   
        safety_settings=None, 
    )

    question = st.text_input("Ask a question")

    if st.button("Ask") and question:

        docs = retriever.invoke(question)

        context = "\n\n".join(
            doc.page_content for doc in docs
        )

        prompt = f"""
You are an expert document assistant.

Answer ONLY from the context below.

If the answer is not available in the context, reply:
"I couldn't find that information in the uploaded PDF."

Context:
{context}

Question:
{question}

Answer:
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response.text)

        with st.expander("Retrieved Context"):
            for i, doc in enumerate(docs, 1):
                st.markdown(f"### Chunk {i}")
                st.write(doc.page_content)