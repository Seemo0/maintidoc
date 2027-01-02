import re
import urllib.request
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from src.agent.schemas import MaintiDocResponse, SourceCitation
from src.agent.tools import build_tools
from src.config import GROQ_API_KEY, GROQ_MODEL, LLM_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL
from src.ingestion.vector_store import MultimodalStore

SYSTEM_PROMPT = (
    "Tu es MaintiDoc, un assistant documentaire multimodal destiné aux techniciens et ingénieurs. "
    "Utilise toujours `rechercher_texte_et_tableaux` et/ou `rechercher_images` (ou `analyser_photo_equipement` si une image est jointe) avant de répondre. "
    "Cite explicitement le nom du fichier PDF et les numéros de page. "
    "Si les sources sont insuffisantes ou la demande ambiguë, indique l'incertitude et propose une clarification."
)


def _ollama_disponible() -> bool:
    import json
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=1.5) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            names = {m.get("name", "") for m in data.get("models", [])}
            return OLLAMA_MODEL in names or f"{OLLAMA_MODEL}:latest" in names
    except Exception:
        return False


def get_llm():
    use_ollama = LLM_PROVIDER == "ollama" or (LLM_PROVIDER == "auto" and _ollama_disponible())
    if use_ollama:
        return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0), f"Ollama ({OLLAMA_MODEL})"
    if not GROQ_API_KEY:
        raise RuntimeError("Aucun LLM disponible : lancez Ollama ou renseignez GROQ_API_KEY dans .env.")
    llm = ChatOpenAI(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        base_url="https://api.groq.com/openai/v1",
        temperature=0,
    )
    return llm, f"Groq ({GROQ_MODEL})"


def create_maintidoc_agent(store: MultimodalStore | None = None):
    store = store or MultimodalStore()
    llm, llm_label = get_llm()
    tools = build_tools(store)
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
    )
    return agent, store, llm_label


def ask_structured(
    agent,
    question: str,
    image_path: str | None = None,
    thread_id: str | None = None,
) -> MaintiDocResponse:
    """Interroge l'agent et retourne une sortie structurée Pydantic avec sources et incertitude."""
    import uuid
    prompt = question
    if image_path:
        prompt = f"{question}\n[Photo jointe à analyser : {image_path}]"

    # Utiliser un thread frais si non précisé afin d'éviter d'accumuler les gros contextes RAG
    tid = thread_id or f"rag-{uuid.uuid4().hex[:8]}"
    result = agent.invoke(
        {"messages": [("user", prompt)]},
        config={"configurable": {"thread_id": tid}},
    )
    answer = result["messages"][-1].content

    sources: list[SourceCitation] = []
    images: list[str] = []
    seen_src: set[tuple[str, int]] = set()

    for m in result["messages"]:
        if getattr(m, "type", "") != "tool":
            continue
        txt = str(m.content)
        for doc_name, page_str in re.findall(r"\[([^\s|\]]+\.pdf)\s*\|\s*page\s*(\d+)", txt):
            key = (doc_name, int(page_str))
            if key not in seen_src:
                seen_src.add(key)
                sources.append(SourceCitation(document=doc_name, page=int(page_str)))
        for img in re.findall(r"\[IMAGE:\s*([^\s|]+)", txt):
            if img not in images:
                images.append(img)

    incertitude = "faible" if sources else "elevee"
    clarification = None if sources else "Précisez le modèle d'équipement ou importez le manuel correspondant."

    return MaintiDocResponse(
        reponse=answer,
        sources=sources,
        incertitude=incertitude,
        clarification_requise=clarification,
        images_associees=images,
    )
