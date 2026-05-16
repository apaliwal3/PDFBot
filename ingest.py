import os
from typing import List
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb import PersistentClient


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
    text = extract_text_from_pdf(path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = splitter.split_text(text)

    client = PersistentClient(path=chroma_dir)
    collection = client.get_or_create_collection(name=collection_name)

    # create ids and metadata
    ids = [f"{os.path.basename(path)}_{i}" for i in range(len(docs))]
    metadatas = [{"source": os.path.basename(path), "chunk": i} for i in range(len(docs))]

    # embed documents
    embeddings = embeddings_fn(docs)

    collection.add(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)
