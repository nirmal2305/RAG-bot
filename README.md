# PDF RAG Chatbot

This project is a Streamlit-based Retrieval-Augmented Generation (RAG) application that lets you upload a PDF and ask questions about its content. The app uses LangChain, FAISS, and Google Gemini to index the document, retrieve relevant chunks, and generate grounded answers.

## Features

- Upload a PDF document
- Split the document into searchable chunks
- Create vector embeddings with Google Gemini
- Retrieve relevant context from the uploaded PDF
- Answer questions using a generative language model

## Tech Stack

- Streamlit for the web interface
- LangChain for document processing and retrieval
- FAISS for vector search
- Google Gemini for embeddings and chat generation

## Prerequisites

- Python 3.9 or newer
- A Google Gemini API key

## Installation

1. Clone or open the project folder.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Environment Setup

Create a `.env` file in the project root and add your Google API key:

```env
GOOGLE_API_KEY=your_google_api_key_here
```

## Run the Application

Start the app with:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal in your browser.

## Project Structure

- `app.py` - Main Streamlit application
- `requirements.txt` - Python dependencies
- `README.md` - Project documentation

## Notes

- The app expects a PDF file upload before answering questions.
- Answers are generated from the retrieved context and are intended to be grounded in the uploaded document.
- Make sure your Google API key has access to the Gemini models used by the app.
