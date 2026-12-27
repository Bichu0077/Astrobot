# scripts/embedder.py

import json
from pathlib import Path
from typing import List

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
import logging


def load_chunks_from_jsonl(chunk_path: Path) -> List[Document]:
    """Load and parse chunks from a .jsonl file."""
    docs = []
    with open(chunk_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            doc = Document(
                page_content=record["content"],
                metadata={
                    "topic": record.get("topic"),
                    "category": record.get("category"),
                    "chunk_id": record.get("chunk_id"),
                    "source_file": chunk_path.name,
                },
            )
            docs.append(doc)
    return docs


# Questions and documents must use the same model. app/llm_engine.py loads this path.
EMBED_MODEL = "./models/paraphrase-albert-small-v2"


def load_all_documents(chunks_dir: str = "data/chunks") -> List[Document]:
    """Load every chunk, keeping one copy of text that appears in two categories."""
    unique = {}
    for path in sorted(Path(chunks_dir).rglob("*.jsonl")):
        for doc in load_chunks_from_jsonl(path):
            if doc.page_content.strip():
                unique.setdefault(doc.page_content, doc)
    return list(unique.values())


def build_vectorstore_from_chunks(
    chunks_dir: str = "data/chunks",
    vectorstore_dir: str = "vectorstore/faiss_index"
):
    """Embedds all chunked .jsonl files and saves them to a FAISS index."""

    embed_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    all_docs = load_all_documents(chunks_dir)

    print(f"[INFO] Total documents to embed: {len(all_docs)}")

    if not all_docs:
        raise ValueError("No documents found to embed.")

    print("[INFO] Generating embeddings and building FAISS index...")
    vectorstore = FAISS.from_documents(all_docs, embed_model)
    if vectorstore.index.ntotal != len(all_docs):
        raise RuntimeError(f"Indexed {vectorstore.index.ntotal} of {len(all_docs)} chunks.")
    Path(vectorstore_dir).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(vectorstore_dir)
    print(f"[SUCCESS] {vectorstore.index.ntotal} vectors saved to: {vectorstore_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_vectorstore_from_chunks()
