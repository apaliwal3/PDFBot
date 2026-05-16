import logging
import os
import shutil
import streamlit as st
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from ingest import ingest_pdf
from chromadb import PersistentClient


CHROMA_DIR = "./chroma_storage"
COLLECTION_NAME = "pdfbot"


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

load_dotenv()


def get_chroma_client():
    return PersistentClient(path=CHROMA_DIR)


def clear_storage():
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)


def main():
    logger.info("App run: main() start")
    st.set_page_config(page_title="PDFBot", layout="wide")

    st.title("PDFBot")

    if "llm" not in st.session_state:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        embed_model = os.getenv("OLLAMA_EMBED_MODEL", "mxbai-embed-large")
        chat_model = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")

        logger.info("Initializing LLM/embeddings", extra={"base_url": base_url, "embed_model": embed_model, "chat_model": chat_model})
        st.session_state.emb = OllamaEmbeddings(model=embed_model, base_url=base_url)
        st.session_state.llm = ChatOllama(model=chat_model, base_url=base_url, temperature=0.0)

    if "ingested_files" not in st.session_state:
        st.session_state.ingested_files = set()

    col1, col2 = st.columns([3, 1])

    with col2:
        st.header("Controls")
        uploaded = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
        if uploaded:
            logger.info("Upload detected", extra={"count": len(uploaded), "files": [f.name for f in uploaded]})
            for f in uploaded:
                if f.name in st.session_state.ingested_files:
                    logger.info("Skipping already ingested file", extra={"file": f.name})
                    continue
                path = os.path.join("./uploads", f.name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as out:
                    out.write(f.getbuffer())
                with st.spinner(f"Ingesting {f.name}..."):
                    logger.info("Ingest start", extra={"path": path})
                    ingest_pdf(path, CHROMA_DIR, COLLECTION_NAME, st.session_state.emb.embed_documents)
                    logger.info("Ingest done", extra={"path": path})
                    st.session_state.ingested_files.add(f.name)
            st.success("Ingested uploaded PDFs.")

        if st.button("Clear Storage"):
            logger.info("Clear storage requested")
            clear_storage()
            st.session_state.ingested_files = set()
            st.success("Cleared Chroma storage.")

    with col1:
        st.header("Chat")
        query = st.text_input("Ask a question about your PDFs:")
        if st.button("Ask") and query:
            logger.info("Ask clicked", extra={"query": query})
            client = get_chroma_client()
            try:
                collection = client.get_collection(name=COLLECTION_NAME)
            except Exception:
                logger.warning("Collection missing", extra={"collection": COLLECTION_NAME})
                st.warning("No documents ingested yet.")
                return

            # embed query
            logger.info("Embedding query")
            q_emb = st.session_state.emb.embed_query(query)

            results = collection.query(query_embeddings=[q_emb], n_results=5, include=["documents", "metadatas"])
            docs = []
            if results and len(results.get('documents', [])):
                # results['documents'] is list of lists per query
                docs = results['documents'][0]

            logger.info("Retrieved docs", extra={"doc_count": len(docs)})

            context = "\n\n---\n\n".join(docs)
            
            # Using ChatPromptTemplate and LCEL (LangChain Expression Language)
            template = """Use the following extracted document passages to answer the question. If the answer isn't contained, say you don't know.

Context:
{context}

Question: {question}

Answer:"""
            
            prompt = ChatPromptTemplate.from_template(template)
            chain = prompt | st.session_state.llm
            
            with st.spinner("Generating answer..."):
                logger.info("LLM invoke start")
                answer = chain.invoke({"context": context, "question": query})
                logger.info("LLM invoke done")
                
            st.markdown("**Answer:**")
            st.write(answer.content)


if __name__ == "__main__":
    main()
