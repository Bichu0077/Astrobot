"""
Measures retrieval on its own: does the right article appear in the top results?

    python -m scripts.evaluate_retrieval

Each question lists the article or articles that answer it. This checks the
article, not the exact passage, so read it as an upper bound on quality.
"""

import json
from pathlib import Path

QUESTIONS = Path("tests/retrieval_questions.json")
OUTPUT = Path("results/retrieval_report.json")
TOP_K = 4  # the number of chunks the app passes to the LLM


def article_of(metadata: dict) -> str:
    return metadata["source_file"].removesuffix("_chunks.jsonl")


def score(ranked: list[list[str]], expected: list[list[str]], k: int = TOP_K) -> dict:
    """ranked[i] holds the retrieved articles for question i, best first."""
    ranks = [
        next((pos for pos, name in enumerate(names[:k], 1) if name in answers), None)
        for names, answers in zip(ranked, expected)
    ]
    n = len(ranks)
    return {
        "questions": n,
        "hit_rate@1": round(sum(r == 1 for r in ranks) / n, 3),
        f"hit_rate@{k}": round(sum(r is not None for r in ranks) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
    }


def main():
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
    from scripts.embedder import EMBED_MODEL

    store = FAISS.load_local(
        "vectorstore/faiss_index",
        HuggingFaceEmbeddings(model_name=EMBED_MODEL),
        allow_dangerous_deserialization=True,
    )
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    ranked = [
        [article_of(d.metadata) for d in store.similarity_search(item["question"], k=TOP_K)]
        for item in items
    ]
    report = {"vectors": store.index.ntotal, **score(ranked, [i["articles"] for i in items])}
    report["misses"] = [
        {"question": i["question"], "expected": i["articles"], "retrieved": r}
        for i, r in zip(items, ranked) if not set(r) & set(i["articles"])
    ]
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
