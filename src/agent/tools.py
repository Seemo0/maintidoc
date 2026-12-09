from langchain_core.tools import tool
from src.ingestion.vector_store import MultimodalStore


def build_tools(store: MultimodalStore):
    """Crée les outils de recherche multimodale pour l'agent LangChain."""

    @tool
    def rechercher_texte_et_tableaux(requete: str, k: int = 4) -> str:
        """Recherche les passages textuels, tableaux et légendes d'images les plus pertinents dans les PDF indexés."""
        results = store.search_text(requete, k=k)
        if not results:
            return "Aucun passage indexé trouvé."
        blocks = []
        for r in results:
            blocks.append(
                f"[{r['source']} | page {r['page']} | type={r['chunk_type']} | score={r['score']:.3f}]\n{r['content']}"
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

    return [rechercher_texte_et_tableaux, rechercher_images]
