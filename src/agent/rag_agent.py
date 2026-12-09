import urllib.request
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from src.agent.tools import build_tools
from src.config import GROQ_API_KEY, GROQ_MODEL, LLM_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL
from src.ingestion.vector_store import MultimodalStore

SYSTEM_PROMPT = (
    "Tu es MaintiDoc, un assistant documentaire multimodal destiné aux techniciens et ingénieurs. "
    "Utilise toujours les outils `rechercher_texte_et_tableaux` et/ou `rechercher_images` avant de répondre. "
    "Cite explicitement le nom du document et les numéros de page des sources utilisées."
)


def _ollama_disponible() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=1.5) as resp:
            return resp.status == 200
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
