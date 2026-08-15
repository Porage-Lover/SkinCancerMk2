import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DOCS_DIR = os.path.join(os.path.dirname(__file__), "../data/reference_docs")
DB_DIR = os.path.join(os.path.dirname(__file__), "../data/chroma_db")

def ingest():
    pdf_files = glob.glob(os.path.join(DOCS_DIR, "*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDFs found in {DOCS_DIR}. Please add some guidelines.")
        return

    documents = []
    for pdf in pdf_files:
        logger.info(f"Loading {pdf}")
        try:
            loader = PyPDFLoader(pdf)
            documents.extend(loader.load())
        except Exception as e:
            logger.error(f"Failed to load {pdf}: {e}")

    if not documents:
        logger.warning("No documents loaded.")
        return

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    logger.info(f"Split into {len(chunks)} chunks.")

    logger.info("Initializing HuggingFaceEmbeddings (BAAI/bge-m3)...")
    model_kwargs = {'device': 'cpu'}
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs=model_kwargs
    )

    logger.info(f"Persisting vector database to {DB_DIR}...")
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    logger.info("Ingestion complete.")

if __name__ == "__main__":
    ingest()
