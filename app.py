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
                    try:
                        ingest_pdf(path, CHROMA_DIR, COLLECTION_NAME, st.session_state.emb.embed_documents)
                        logger.info("Ingest done", extra={"path": path})
                        st.session_state.ingested_files.add(f.name)
                    except Exception as e:
                        logger.error(f"Failed to ingest {f.name}: {e}")
                        st.error(f"Failed to ingest {f.name}: {str(e)}")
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
            metadatas = []
            if results and len(results.get('documents', [])):
                # results fields are lists per query
                docs = results['documents'][0]
                metadatas = results.get('metadatas', [[]])[0]

            logger.info("Retrieved docs", extra={"doc_count": len(docs)})

            # Build context with numbered chunks and keep short excerpts for display
            chunk_excerpts = []
            context_parts = []
            for i, doc in enumerate(docs):
                display_num = i + 1
                excerpt = doc.strip().replace("\n", " ")[:180]
                # metadata for this chunk if available
                meta = metadatas[i] if i < len(metadatas) else {}
                src = meta.get("source", "Unknown")
                doc_num = meta.get("doc_num", "?")
                chunk_excerpts.append({"num": display_num, "excerpt": excerpt, "source": src, "doc_num": doc_num})
                context_parts.append(f"[Chunk {display_num}]\n{doc}")
            context = "\n\n---\n\n".join(context_parts)

            # Using ChatPromptTemplate and LCEL (LangChain Expression Language)
            template = """You are a helpful assistant. Use the following numbered document chunks to provide a thorough and detailed answer to the question.

- If the answer is found in the chunks, provide a comprehensive response with relevant details and context.
- Cite the specific chunk numbers when referring to sources (e.g., "(see Chunk 1)").
- Do not repeat or quote the chunk text in your answer; only cite chunk numbers when referencing sources.
- When combining information from multiple chunks, reference all chunk numbers used.
- If the answer isn't contained in the chunks, clearly state that you don't know.
- Be detailed and thorough; use the chunks to ground your response.

Chunks:
{context}

Question: {question}

Answer (cite chunks by number):"""
            
            prompt = ChatPromptTemplate.from_template(template)
            chain = prompt | st.session_state.llm
            
            with st.spinner("Generating answer..."):
                logger.info("LLM invoke start")
                answer = chain.invoke({"context": context, "question": query})
                logger.info("LLM invoke done")
                
            st.markdown("**Answer:**")
            st.write(answer.content)

            # Display numbered chunk list with short excerpts and their source info
            st.markdown("**Chunks:**")
            for ch in chunk_excerpts:
                src = ch.get("source", "Unknown")
                docn = ch.get("doc_num", "?")
                st.caption(f"Chunk {ch['num']} — {src} (Document {docn}): {ch['excerpt']}")

            logger.info("Answer displayed", extra={"chunks_shown": len(chunk_excerpts)})


if __name__ == "__main__":
    main()
