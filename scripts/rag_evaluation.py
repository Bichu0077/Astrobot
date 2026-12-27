from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import numpy as np
from bert_score import score as bert_score
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from rouge_score import rouge_scorer
from scripts.retrieval_utils import build_retriever, load_embedder, load_vectorstore

load_dotenv()

DEFAULT_VECTORSTORE_DIR = "vectorstore/faiss_index"
DEFAULT_EVAL_DATASET = "data/eval_data.json"
DEFAULT_RESULTS_PATH = "results/eval_report.json"
DEFAULT_MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
DEFAULT_EMBEDDING_MODEL = os.getenv("EVAL_EMBEDDING_MODEL", "./models/paraphrase-albert-small-v2")
DEFAULT_BERTSCORE_MODEL = os.getenv("BERTSCORE_MODEL_TYPE", "distilbert-base-uncased")

SYSTEM_PROMPT = (
    "You are AstroBot, a space-themed assistant. Answer the question using the "
    "provided context only. If the context is not enough, say that clearly and "
    "avoid inventing facts. Keep the tone concise, helpful, and friendly."
)


def load_eval_dataset(dataset_path: str | Path) -> list[dict[str, Any]]:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must be a JSON array of objects.")

    required_fields = {"question", "ground_truth_answer", "relevant_chunk_keywords"}
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Eval item at index {index} is not an object.")
        missing = required_fields - set(item)
        if missing:
            raise ValueError(f"Eval item at index {index} is missing fields: {sorted(missing)}")
        if not isinstance(item["relevant_chunk_keywords"], list):
            raise ValueError(
                f"Eval item at index {index} must provide relevant_chunk_keywords as a list."
            )

    return data


def load_llm(model_name: str | None = None) -> ChatGroq:
    return ChatGroq(
        model=model_name or DEFAULT_MODEL_NAME,
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3,
    )


def get_all_documents(vectorstore: FAISS) -> list[Any]:
    docstore = getattr(vectorstore, "docstore", None)
    if docstore is None:
        return []

    if hasattr(docstore, "_dict"):
        docs = list(docstore._dict.values())
        return [doc for doc in docs if hasattr(doc, "page_content")]

    index_to_docstore_id = getattr(vectorstore, "index_to_docstore_id", {})
    docs: list[Any] = []
    for docstore_id in index_to_docstore_id.values():
        candidate = docstore.search(docstore_id)
        if hasattr(candidate, "page_content"):
            docs.append(candidate)
    return docs


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token}


def document_key(document: Any) -> tuple[Any, ...]:
    metadata = getattr(document, "metadata", {}) or {}
    return (
        metadata.get("topic"),
        metadata.get("category"),
        metadata.get("chunk_id"),
        normalize_text(getattr(document, "page_content", ""))[:300],
    )


def find_relevant_documents(corpus_docs: Iterable[Any], keywords: list[str]) -> list[Any]:
    normalized_keywords = [keyword.lower().strip() for keyword in keywords if keyword.strip()]
    relevant_docs: list[Any] = []

    for document in corpus_docs:
        content = normalize_text(getattr(document, "page_content", ""))
        if normalized_keywords and all(keyword in content for keyword in normalized_keywords):
            relevant_docs.append(document)

    if relevant_docs:
        return relevant_docs

    for document in corpus_docs:
        content = normalize_text(getattr(document, "page_content", ""))
        if normalized_keywords and any(keyword in content for keyword in normalized_keywords):
            relevant_docs.append(document)

    return relevant_docs


def precision_at_k(relevance_flags: list[int], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = relevance_flags[:k]
    return sum(top_k) / float(k)


def recall_at_k(relevance_flags: list[int], total_relevant: int, k: int) -> float:
    if total_relevant <= 0:
        return 0.0
    top_k = relevance_flags[:k]
    return sum(top_k) / float(total_relevant)


def hit_rate_at_k(relevance_flags: list[int], k: int) -> float:
    return 1.0 if any(relevance_flags[:k]) else 0.0


def reciprocal_rank(relevance_flags: list[int]) -> float:
    for index, flag in enumerate(relevance_flags, start=1):
        if flag:
            return 1.0 / index
    return 0.0


def ndcg_at_k(relevance_flags: list[int], k: int) -> float:
    if k <= 0:
        return 0.0

    def dcg(scores: list[int]) -> float:
        return sum((2**score - 1) / math.log2(position + 2) for position, score in enumerate(scores))

    scores = relevance_flags[:k]
    ideal_scores = sorted(scores, reverse=True)
    ideal_dcg = dcg(ideal_scores)
    if ideal_dcg == 0:
        return 0.0
    return dcg(scores) / ideal_dcg


def cosine_similarity(text_a: str, text_b: str, embedder: Any) -> float:
    vectors = embedder.embed_documents([text_a, text_b])
    a_vector = np.asarray(vectors[0], dtype=np.float32)
    b_vector = np.asarray(vectors[1], dtype=np.float32)
    denominator = float(np.linalg.norm(a_vector) * np.linalg.norm(b_vector))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(a_vector, b_vector) / denominator)


def context_utilization(answer: str, retrieved_docs: list[Any], threshold: float = 0.08) -> float:
    if not retrieved_docs:
        return 0.0

    answer_tokens = tokenize(answer)
    if not answer_tokens:
        return 0.0

    used_chunks = 0
    for document in retrieved_docs:
        chunk_tokens = tokenize(getattr(document, "page_content", ""))
        if not chunk_tokens:
            continue
        overlap = len(answer_tokens & chunk_tokens) / max(1, len(answer_tokens))
        if overlap >= threshold:
            used_chunks += 1

    return used_chunks / float(len(retrieved_docs))


def calculate_generation_metrics(
    question: str,
    ground_truth_answer: str,
    answer: str,
    retrieved_context: str,
    embedder,
) -> dict[str, float]:
    rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge_scores = rouge.score(ground_truth_answer, answer)

    try:
        _, _, bert_f1 = bert_score(
            [answer],
            [ground_truth_answer],
            model_type=DEFAULT_BERTSCORE_MODEL,
            lang="en",
            verbose=False,
            rescale_with_baseline=True,
        )
        bert_f1_value = float(bert_f1[0])
    except Exception:
        bert_f1_value = 0.0

    return {
        "rouge_1": float(rouge_scores["rouge1"].fmeasure),
        "rouge_2": float(rouge_scores["rouge2"].fmeasure),
        "rouge_l": float(rouge_scores["rougeL"].fmeasure),
        "bertscore_f1": bert_f1_value,
        "answer_faithfulness": cosine_similarity(answer, retrieved_context, embedder),
        "answer_relevance": cosine_similarity(question, answer, embedder),
    }


def generate_answer(llm: ChatGroq, question: str, retrieved_context: str) -> str:
    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Question: {question}\n\n"
                    f"Retrieved context:\n{retrieved_context}\n\n"
                    "Answer the question using the context above."
                )
            ),
        ]
    )
    return getattr(response, "content", str(response)).strip()


def evaluate_rag_dataset(
    dataset_path: str | Path = DEFAULT_EVAL_DATASET,
    vectorstore_dir: str | Path = DEFAULT_VECTORSTORE_DIR,
    results_path: str | Path = DEFAULT_RESULTS_PATH,
    model_name: str | None = None,
    top_k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    dataset = load_eval_dataset(dataset_path)
    embedder = load_embedder(DEFAULT_EMBEDDING_MODEL)
    vectorstore = load_vectorstore(vectorstore_dir)
    corpus_docs = get_all_documents(vectorstore)
    llm = load_llm(model_name)
    max_k = max(top_k_values)
    retriever = build_retriever(vectorstore, k=max_k, fetch_k=20, lambda_mult=0.45)

    max_k = max(top_k_values)
    per_sample_results: list[dict[str, Any]] = []

    for sample in dataset:
        question = sample["question"]
        ground_truth_answer = sample["ground_truth_answer"]
        keywords = sample["relevant_chunk_keywords"]

        retrieval_start = time.perf_counter()
        retrieved_docs = retriever.invoke(question)
        retrieval_time = time.perf_counter() - retrieval_start

        relevant_docs = find_relevant_documents(corpus_docs, keywords)
        relevant_keys = {document_key(doc) for doc in relevant_docs}

        relevance_flags = [1 if document_key(doc) in relevant_keys else 0 for doc in retrieved_docs]

        generation_start = time.perf_counter()
        retrieved_context = "\n\n".join(doc.page_content for doc in retrieved_docs)
        answer = generate_answer(llm, question, retrieved_context)
        llm_time = time.perf_counter() - generation_start

        generation_metrics = calculate_generation_metrics(
            question=question,
            ground_truth_answer=ground_truth_answer,
            answer=answer,
            retrieved_context=retrieved_context,
            embedder=embedder,
        )

        retrieval_metrics = {
            f"precision@{k}": precision_at_k(relevance_flags, k) for k in top_k_values
        }
        retrieval_metrics.update(
            {f"recall@{k}": recall_at_k(relevance_flags, len(relevant_keys), k) for k in top_k_values}
        )
        retrieval_metrics.update(
            {f"hit_rate@{k}": hit_rate_at_k(relevance_flags, k) for k in top_k_values}
        )
        retrieval_metrics["mrr"] = reciprocal_rank(relevance_flags)
        retrieval_metrics.update({f"ndcg@{k}": ndcg_at_k(relevance_flags, k) for k in top_k_values})

        context_used = context_utilization(answer, retrieved_docs)
        total_time = retrieval_time + llm_time

        per_sample_results.append(
            {
                "question": question,
                "ground_truth_answer": ground_truth_answer,
                "relevant_chunk_keywords": keywords,
                "retrieved_chunks": [
                    {
                        "rank": index + 1,
                        "topic": doc.metadata.get("topic"),
                        "category": doc.metadata.get("category"),
                        "chunk_id": doc.metadata.get("chunk_id"),
                        "source_file": doc.metadata.get("source_file"),
                        "preview": doc.page_content[:300],
                        "is_relevant": bool(relevance_flags[index]),
                    }
                    for index, doc in enumerate(retrieved_docs)
                ],
                "generated_answer": answer,
                "retrieval_metrics": retrieval_metrics,
                "generation_metrics": generation_metrics,
                "end_to_end_metrics": {
                    "context_utilization": context_used,
                    "retrieval_time_seconds": retrieval_time,
                    "llm_time_seconds": llm_time,
                    "total_time_seconds": total_time,
                },
            }
        )

    aggregate: dict[str, float] = {}
    metric_names = sorted(
        {
            *per_sample_results[0]["retrieval_metrics"].keys(),
            *per_sample_results[0]["generation_metrics"].keys(),
            *per_sample_results[0]["end_to_end_metrics"].keys(),
        }
    )

    for metric_name in metric_names:
        values: list[float] = []
        for sample_result in per_sample_results:
            for section in ("retrieval_metrics", "generation_metrics", "end_to_end_metrics"):
                if metric_name in sample_result[section]:
                    values.append(float(sample_result[section][metric_name]))
                    break
        aggregate[metric_name] = float(mean(values)) if values else 0.0

    report: dict[str, Any] = {
        "config": {
            "dataset_path": str(dataset_path),
            "vectorstore_dir": str(vectorstore_dir),
            "results_path": str(results_path),
            "model_name": model_name or DEFAULT_MODEL_NAME,
            "embedding_model": DEFAULT_EMBEDDING_MODEL,
            "bert_score_model": DEFAULT_BERTSCORE_MODEL,
            "top_k_values": list(top_k_values),
        },
        "summary": aggregate,
        "samples": per_sample_results,
    }

    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with results_file.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print_summary(report)
    return report


def print_summary(report: dict[str, Any]) -> None:
    summary = report["summary"]
    rows = [
        ("Precision@1", summary.get("precision@1", 0.0)),
        ("Precision@3", summary.get("precision@3", 0.0)),
        ("Precision@5", summary.get("precision@5", 0.0)),
        ("Recall@1", summary.get("recall@1", 0.0)),
        ("Recall@3", summary.get("recall@3", 0.0)),
        ("Recall@5", summary.get("recall@5", 0.0)),
        ("MRR", summary.get("mrr", 0.0)),
        ("NDCG@1", summary.get("ndcg@1", 0.0)),
        ("NDCG@3", summary.get("ndcg@3", 0.0)),
        ("NDCG@5", summary.get("ndcg@5", 0.0)),
        ("ROUGE-1", summary.get("rouge_1", 0.0)),
        ("ROUGE-2", summary.get("rouge_2", 0.0)),
        ("ROUGE-L", summary.get("rouge_l", 0.0)),
        ("BERTScore F1", summary.get("bertscore_f1", 0.0)),
        ("Faithfulness", summary.get("answer_faithfulness", 0.0)),
        ("Relevance", summary.get("answer_relevance", 0.0)),
        ("Context Utilization", summary.get("context_utilization", 0.0)),
        ("Retrieval Latency (s)", summary.get("retrieval_time_seconds", 0.0)),
        ("LLM Latency (s)", summary.get("llm_time_seconds", 0.0)),
        ("Total Latency (s)", summary.get("total_time_seconds", 0.0)),
    ]

    print("\nAstroBot RAG Evaluation Summary")
    print("-" * 52)
    print(f"{'Metric':<24} | {'Score':>12}")
    print("-" * 52)
    for metric_name, value in rows:
        print(f"{metric_name:<24} | {value:>12.4f}")
    print("-" * 52)
    print(f"Report saved to: {report['config']['results_path']}")
