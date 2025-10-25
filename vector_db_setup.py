import logging
import pypdf
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


logger = logging.getLogger(__name__)


def setup_vector_db(pdf_path):
    """Setup vector database from PDF"""
    # Load and chunk PDF
    logger.info("Loading PDF: %s", pdf_path)
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    logger.info("Loaded %d page documents", len(documents))

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    logger.info("Split into %d chunks (size=%d, overlap=%d)", len(chunks), 1000, 50)

    # Create vector database
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )
    logger.info("Creating FAISS index with all-mpnet-base-v2 embeddings")
    vector_db = FAISS.from_documents(chunks, embeddings)
    logger.info("Vector DB ready")

    return vector_db


def get_local_content(vector_db, query):
    """Get content from vector database"""
    logger.info("Local similarity search (k=5) for query='%s'", query)
    docs = vector_db.similarity_search(query, k=5)
    logger.info("Retrieved %d docs from vector DB", len(docs))
    return " ".join([doc.page_content for doc in docs])