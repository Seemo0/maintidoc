import math
import re


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(
    dense_hits: list[dict],
    bm25_hits: list[dict],
    k_rrf: int = 60,
    top_k: int = 8,
) -> list[dict]:
    """Fusionne les classements dense et BM25 via Reciprocal Rank Fusion (RRF)."""
    scores: dict[tuple, float] = {}
    items: dict[tuple, dict] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        key = (hit["source"], hit["page"], hit["content"][:80])
        scores[key] = scores.get(key, 0.0) + 1.0 / (k_rrf + rank)
        items[key] = hit

    for rank, hit in enumerate(bm25_hits, start=1):
        key = (hit["source"], hit["page"], hit["content"][:80])
        scores[key] = scores.get(key, 0.0) + 1.0 / (k_rrf + rank)
        items.setdefault(key, hit)

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    fused = []
    for key, rrf_score in ordered:
        entry = dict(items[key])
        entry["rrf_score"] = rrf_score
        fused.append(entry)
    return fused


def rerank_passages(query: str, passages: list[dict], top_k: int = 4) -> list[dict]:
    """Reclasse les passages en combinant score RRF/vectoriel et recouvrement lexical exact."""
    q_tokens = set(_tokenize(query))
    if not passages:
        return []

    reranked = []
    for p in passages:
        p_tokens = set(_tokenize(p["content"]))
        overlap = len(q_tokens & p_tokens) / max(len(q_tokens), 1)
        base_score = p.get("rrf_score", p.get("score", 0.0))
        # Bonus si des termes techniques exacts (codes erreur, modèles) apparaissent
        exact_codes = [t for t in q_tokens if any(ch.isdigit() for ch in t)]
        code_bonus = 0.25 if any(c in p["content"].lower() for c in exact_codes) else 0.0
        final_score = float(base_score) + 0.5 * overlap + code_bonus
        entry = dict(p)
        entry["rerank_score"] = final_score
        reranked.append(entry)

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]


def ndcg_at_k(relevances: list[int], k: int = 5) -> float:
    """Calcule le nDCG@k pour une liste ordonnée de pertinences binaires (0/1)."""
    rels = relevances[:k]
    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(rels))
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(relevances: list[int], k: int = 10) -> float:
    """Calcule le MRR@k pour une liste ordonnée de pertinences binaires (0/1)."""
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            return 1.0 / idx
    return 0.0
