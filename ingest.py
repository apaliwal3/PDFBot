import os
import logging
from typing import List
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb import PersistentClient


logger = logging.getLogger(__name__)


def extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n\n".join(pages)


def ingest_pdf(
    path: str,
    chroma_dir: str,
    collection_name: str,
    embeddings_fn,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
):
    """Ingest a PDF into Chroma vector store.
    
    Ensures the chroma_dir has proper permissions before attempting to write.
    """
    # Ensure chroma_dir exists and has write permissions
    os.makedirs(chroma_dir, exist_ok=True)
    if not os.access(chroma_dir, os.W_OK):
        logger.warning(f"Chroma dir {chroma_dir} not writable, attempting to fix permissions")
        try:
            os.chmod(chroma_dir, 0o755)
        except Exception as e:
            logger.error(f"Failed to fix permissions: {e}")
    
    text = extract_text_from_pdf(path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = splitter.split_text(text)

    try:
        client = PersistentClient(path=chroma_dir)
        collection = client.get_or_create_collection(name=collection_name)

        # create ids and metadata
        ids = [f"{os.path.basename(path)}_{i}" for i in range(len(docs))]
        metadatas = [
            {"source": os.path.basename(path), "doc_num": i + 1}
            for i in range(len(docs))
        ]

        # embed documents
        embeddings = embeddings_fn(docs)

        collection.add(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)
        logger.info(f"Successfully ingested {len(docs)} documents from {os.path.basename(path)}")
    except Exception as e:
        logger.error(f"Error during ingest: {e}")
        raise
