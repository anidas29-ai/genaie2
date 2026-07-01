import os
import json
import requests
import streamlit as st
from pypdf import PdfReader
from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document

# --- Configuration & Styling ---
st.set_page_config(page_title="Land Policy RAG Assistant", page_icon="📜", layout="wide")
st.title("📜 Land Policy RAG Assistant")
st.write("Ask questions about your land policy framework documents using a local Llama 3.2 model.")

# --- Custom Ollama Embeddings Class ---
class OllamaEmbeddings(Embeddings):
    def __init__(self, model='llama3.2', url='http://localhost:11434/api/embeddings'):
        self.model = model
        self.url = url

    def embed(self, text):
        headers = {'Content-Type': 'application/json'}
        payload = {'model': self.model, 'prompt': text}
        try:
            response = requests.post(self.url, headers=headers, data=json.dumps(payload))
            if response.status_code == 200:
                response_json = response.json()
                if 'embedding' in response_json:
                    return response_json['embedding']
                else:
                    st.error("Key 'embedding' not found in Ollama response.")
                    return None
            else:
                st.error(f"Ollama Error {response.status_code}: {response.text}")
                return None
        except Exception as e:
            st.error(f"Failed to connect to Ollama: {e}")
            return None

    def embed_documents(self, texts):
        return [self.embed(text) for text in texts if text.strip()]

    def embed_query(self, text):
        return self.embed(text)

# --- Helper Functions ---
def get_llm():
    """Connect to local Llama 3.2 model via Ollama"""
    return Ollama(
        model="llama3.2",
        temperature=1.0  # Fixed typo from notebook 'temparature'
    )

def extract_text_from_pdf(pdf_file, num_pages=5):
    """Extracts text from an uploaded PDF file or file path"""
    reader = PdfReader(pdf_file)
    text = ""
    pages = reader.pages[:num_pages] if num_pages else reader.pages
    for page in pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text

@st.cache_resource
def initialize_rag(pdf_file):
    """Processes the document and creates the FAISS vector store backend"""
    with st.spinner("Processing PDF and generating vector embeddings..."):
        # 1. Load and extract text
        document_text = extract_text_from_pdf(pdf_file, num_pages=5)
        
        if not document_text.strip():
            return None
            
        # 2. Split document into chunks
        text_splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=256,
            chunk_overlap=32
        )
        text_chunks = text_splitter.split_text(document_text)
        
        # 3. Convert to LangChain Document objects
        documents = [Document(page_content=chunk) for chunk in text_chunks]
        
        # 4. Initialize custom embeddings and FAISS Knowledge Base
        embeddings = OllamaEmbeddings()
        knowledge_base = FAISS.from_documents(documents, embeddings)
        return knowledge_base

# --- User Interface ---
st.sidebar.header("Document Settings")

# Fallback mechanism: check if your default file exists locally
default_pdf_path = "land_policy_framework.pdf"
default_file_exists = os.path.exists(default_pdf_path)

uploaded_file = st.sidebar.file_uploader("Upload a Land Policy PDF", type=["pdf"])

# Determine which file to target
target_file = None
if uploaded_file is not None:
    target_file = uploaded_file
elif default_file_exists:
    target_file = default_pdf_path
    st.sidebar.info(f"Using default file: `{default_pdf_path}`")
else:
    st.sidebar.warning("Please upload a PDF file or place `land_policy_framework.pdf` in the root directory.")

# Process the pipeline if a file is present
if target_file:
    knowledge_base = initialize_rag(target_file)
    
    if knowledge_base:
        st.success("Knowledge Base successfully loaded and ready!")
        
        # Setup Retrieval QA Chain
        llm = get_llm()
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=knowledge_base.as_retriever()
        )
        
        # User Question Input
        st.subheader("Ask a Question")
        question = st.text_input(
            "Enter your question regarding the document:",
            placeholder="e.g., Summarize this document"
        )
        
        if question:
            with st.spinner("Thinking..."):
                try:
                    response = qa_chain.invoke({"query": question})
                    st.markdown("### Answer:")
                    st.write(response["result"])
                except Exception as e:
                    st.error(f"An error occurred while fetching the answer: {e}")
    else:
        st.error("Could not extract text from the document. Please verify the PDF content.")