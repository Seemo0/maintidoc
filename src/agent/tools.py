from langchain_core.tools import tool
from src.ingestion.image_processor import describe_image
from src.ingestion.vector_store import MultimodalStore


def build_tools(store: MultimodalStore):
    """Crée les outils de recherche multimodale hybride pour l'agent LangChain."""

    @tool
    def rechercher_texte_et_tableaux(requete: str, k: int = 3) -> str:
        """Recherche hybride (BM25 + vecteurs + reranking) dans les passages, tableaux et légendes des PDF."""
        results = store.search_hybrid(requete, k=k, use_reranker=True)
        if not results:
            return "Aucun passage indexé trouvé."
        blocks = []
        for r in results:
            score = r.get("rerank_score", r.get("rrf_score", r.get("score", 0.0)))
            extrait = r["content"][:700]
            blocks.append(
                f"[{r['source']} | page {r['page']} | type={r['chunk_type']} | score={score:.3f}]\n{extrait}"
            )
        return "\n\n---\n\n".join(blocks)

    @tool
    def rechercher_images(requete: str, k: int = 2) -> str:
        """Recherche les figures et schémas extraits des PDF grâce aux embeddings CLIP."""
        results = store.search_images(requete, k=k)
        if not results:
            return "Aucune image indexée trouvée."
        lines = []
        for r in results:
            lines.append(
                f"[IMAGE: {r['image_path']} | {r['source']} page {r['page']} | score={r['score']:.3f}] {r['description']}"
            )
        return "\n".join(lines)

    @tool
    def analyser_photo_equipement(chemin_image: str, question: str = "") -> str:
        """Analyse une photo envoyée par l'utilisateur (VLM) et retrouve les figures similaires dans les manuels (CLIP)."""
        description = describe_image(chemin_image, question=question)
        similaires = store.search_images_by_image(chemin_image, k=2)
        lignes = [f"Analyse visuelle : {description}"]
        for r in similaires:
            lignes.append(
                f"[IMAGE: {r['image_path']} | {r['source']} page {r['page']} | score={r['score']:.3f}] {r['description']}"
            )
        return "\n".join(lignes)

    return [rechercher_texte_et_tableaux, rechercher_images, analyser_photo_equipement]
