from src.agent.rag_agent import ask_structured, create_maintidoc_agent
from src.agent.schemas import MaintiDocResponse
from src.ingestion.vector_store import MultimodalStore
from src.retrieval.reranker import mrr_at_k, ndcg_at_k, rerank_passages


def test_hybrid_search_and_reranker():
    store = MultimodalStore()
    hits = store.search_hybrid("Scaled Dot-Product Attention", k=4, use_reranker=True)
    assert len(hits) >= 1
    assert "rerank_score" in hits[0]
    assert ndcg_at_k([1, 0, 1, 0, 0], k=5) > 0.7
    assert mrr_at_k([0, 1, 0], k=10) == 0.5


def test_image_to_image_search():
    store = MultimodalStore()
    img_hits = store.search_images("Transformer architecture", k=1)
    assert len(img_hits) == 1
    similar = store.search_images_by_image(img_hits[0]["image_path"], k=2)
    assert len(similar) >= 1
    assert similar[0]["image_path"] == img_hits[0]["image_path"]


def test_structured_agent_response():
    agent, _, _ = create_maintidoc_agent()
    resp = ask_structured(agent, "Qu'est-ce que Multi-Head Attention ? Cite la page.", thread_id="test-etape2")
    assert isinstance(resp, MaintiDocResponse)
    assert len(resp.reponse) > 20
    assert resp.incertitude in {"faible", "moyenne", "elevee"}
