"""Comparaison de recherche sans reranker vs avec reranker (nDCG@5 et MRR@10)."""

from src.ingestion.vector_store import MultimodalStore
from src.retrieval.reranker import mrr_at_k, ndcg_at_k


BENCHMARK = [
    ("Scaled Dot-Product Attention", ["scaled dot-product attention", "softmax"]),
    ("Multi-Head Attention", ["multi-head attention", "projections"]),
    ("Positional Encoding", ["positional encoding", "sine and cosine"]),
    ("BLEU score WMT 2014 English-to-German", ["bleu", "english-to-german"]),
]


def _relevances(hits: list[dict], keywords: list[str]) -> list[int]:
    return [1 if any(kw in h["content"].lower() for kw in keywords) else 0 for h in hits]


def main():
    store = MultimodalStore()
    ndcg_no_rr, mrr_no_rr = [], []
    ndcg_rr, mrr_rr = [], []

    for query, keywords in BENCHMARK:
        hits_base = store.search_hybrid(query, k=10, use_reranker=False)
        hits_rerank = store.search_hybrid(query, k=10, use_reranker=True)

        rel_base = _relevances(hits_base, keywords)
        rel_rr = _relevances(hits_rerank, keywords)

        ndcg_no_rr.append(ndcg_at_k(rel_base, k=5))
        mrr_no_rr.append(mrr_at_k(rel_base, k=10))
        ndcg_rr.append(ndcg_at_k(rel_rr, k=5))
        mrr_rr.append(mrr_at_k(rel_rr, k=10))

    print("=== Évaluation Reranker (Étape 2) ===")
    print(f"Sans reranker | nDCG@5: {sum(ndcg_no_rr)/len(ndcg_no_rr):.3f} | MRR@10: {sum(mrr_no_rr)/len(mrr_no_rr):.3f}")
    print(f"Avec reranker | nDCG@5: {sum(ndcg_rr)/len(ndcg_rr):.3f} | MRR@10: {sum(mrr_rr)/len(mrr_rr):.3f}")


if __name__ == "__main__":
    main()
