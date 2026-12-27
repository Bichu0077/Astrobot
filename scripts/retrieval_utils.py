from __future__ import annotations

import os
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_EMBEDDING_MODEL = os.getenv("ASTROBOT_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_RETRIEVAL_K = int(os.getenv("ASTROBOT_RETRIEVAL_K", "5"))
DEFAULT_RETRIEVAL_FETCH_K = int(os.getenv("ASTROBOT_RETRIEVAL_FETCH_K", "20"))
DEFAULT_RETRIEVAL_LAMBDA = float(os.getenv("ASTROBOT_RETRIEVAL_LAMBDA", "0.45"))


def load_embedder(model_name: str | None = None) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=model_name or DEFAULT_EMBEDDING_MODEL)


def load_vectorstore(
    vectorstore_dir: str | Path = "vectorstore/faiss_index",
    model_name: str | None = None,
) -> FAISS:
    vectorstore_path = Path(vectorstore_dir)
    if not (vectorstore_path / "index.faiss").exists():
        raise FileNotFoundError(f"FAISS index not found in {vectorstore_path}")

    return FAISS.load_local(
        str(vectorstore_path),
        load_embedder(model_name),
        allow_dangerous_deserialization=True,
    )


def build_retriever(
    vectorstore: FAISS,
    *,
    k: int | None = None,
    fetch_k: int | None = None,
    lambda_mult: float | None = None,
):
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k or DEFAULT_RETRIEVAL_K,
            "fetch_k": fetch_k or DEFAULT_RETRIEVAL_FETCH_K,
            "lambda_mult": lambda_mult if lambda_mult is not None else DEFAULT_RETRIEVAL_LAMBDA,
        },
    )
