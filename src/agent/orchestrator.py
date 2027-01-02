import asyncio
import json
import re
from typing import Literal, TypedDict

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agent.rag_agent import ask_structured, create_maintidoc_agent, get_llm
from src.config import MCP_MAINTENANCE_URL
from src.ingestion.image_processor import describe_image
from src.ingestion.vector_store import MultimodalStore
from src.mcp.maintenance_db import MaintenanceDB, compute_approval_token


class MaintiDocState(TypedDict):
    demande: str
    image_path: str | None
    user_id: str
    equipment_id: str
    categorie: str
    historique: str
    tickets_ouverts: str
    brouillon_ticket: dict | None
    approuve: bool | None
    reponse_finale: str
    sources: list[dict]
    images_associees: list[str]


def _call_mcp_or_local(tool_name: str, args: dict, db: MaintenanceDB) -> str:
    """Appelle le serveur MCP Maintenance si actif, sinon bascule sur MaintenanceDB local."""
    async def _remote():
        client = MultiServerMCPClient(
            {"maintenance": {"transport": "streamable_http", "url": MCP_MAINTENANCE_URL}}
        )
        tools = await client.get_tools()
        target = next(t for t in tools if t.name == tool_name)
        res = await target.ainvoke(args)
        if isinstance(res, list):
            return "\n".join(b.get("text", "") for b in res if isinstance(b, dict))
        return str(res)

    try:
        return asyncio.run(_remote())
    except Exception:
        if tool_name == "get_equipment_history":
            rows = db.get_history(args["equipment_id"])
            return json.dumps({"equipment_id": args["equipment_id"].upper(), "history": rows}, ensure_ascii=False)
        if tool_name == "get_open_tickets":
            rows = db.get_open_tickets(args["equipment_id"])
            return json.dumps({"equipment_id": args["equipment_id"].upper(), "open_tickets": rows}, ensure_ascii=False)
        if tool_name == "create_ticket":
            return json.dumps(db.create_ticket(**args), ensure_ascii=False)
        raise


def build_maintidoc_orchestrator(store: MultimodalStore | None = None, db: MaintenanceDB | None = None):
    store = store or MultimodalStore()
    db = db or MaintenanceDB()
    rag_agent, _, llm_label = create_maintidoc_agent(store)
    llm, _ = get_llm()

    def noeud_orchestrateur(state: MaintiDocState) -> dict:
        if state.get("reponse_finale"):
            return {}
        txt = state["demande"].lower()
        mots_maint = ("ticket", "historique", "intervention", "panne", "imp-", "px-", "comp-")
        if any(m in txt for m in mots_maint) or re.search(r"\b[A-Z]{2,5}-[A-Z0-9-]+\b", state["demande"]):
            cat = "maintenance"
        else:
            cat = "documentation"
        return {"categorie": cat}

    def route_orchestrateur(state: MaintiDocState) -> Literal["agent_documentaire", "consulter_maintenance", "__end__"]:
        if state.get("reponse_finale"):
            return "__end__"
        return "consulter_maintenance" if state["categorie"] == "maintenance" else "agent_documentaire"

    def noeud_documentaire(state: MaintiDocState) -> dict:
        all_chunks = store._all_text_chunks()
        indexed_names = sorted({c["source"] for c in all_chunks})
        q_low = state["demande"].lower()
        q_words = [w for w in re.findall(r"\w+", q_low) if len(w) >= 2]

        # Si la question mentionne un nom de fichier indexé (ex: "cv", "cours_1", "attention"), cibler ce PDF
        matched_sources = [
            name for name in indexed_names
            if any(w in name.lower() for w in q_words if w not in {"the", "from", "with", "tell", "me", "pdf", "file", "uploaded", "what", "about", "que", "est", "les", "des", "dans", "pour", "sur"})
        ]

        if matched_sources:
            target_chunks = [c for c in all_chunks if c["source"] in matched_sources]
            hits = store.search_hybrid(state["demande"], k=10, use_reranker=True)
            filtered_hits = [h for h in hits if h["source"] in matched_sources][:3]
            if not filtered_hits:
                filtered_hits = target_chunks[:3]
            hits = filtered_hits
        else:
            hits = store.search_hybrid(state["demande"], k=3, use_reranker=True)

        sources = []
        seen = set()
        ctx_blocks = []
        for h in hits:
            key = (h["source"], h["page"])
            if key not in seen:
                seen.add(key)
                sources.append({"document": h["source"], "page": h["page"]})
            ctx_blocks.append(f"[{h['source']} | page {h['page']}]\n{h['content'][:700]}")

        images = []
        image_desc = ""
        if state.get("image_path"):
            image_desc = describe_image(state["image_path"], question=state["demande"])
            img_hits = store.search_images_by_image(state["image_path"], k=2)
            images = [im["image_path"] for im in img_hits]
        elif matched_sources:
            img_hits = store.search_images(state["demande"], k=6)
            images = [im["image_path"] for im in img_hits if im["source"] in matched_sources][:2]
        else:
            img_hits = store.search_images(state["demande"], k=2)
            images = [im["image_path"] for im in img_hits]

        if image_desc:
            return {
                "reponse_finale": image_desc,
                "sources": sources,
                "images_associees": images,
            }

        if not ctx_blocks:
            return {
                "reponse_finale": "Aucun passage indexé trouvé. Importez et indexez un PDF dans l'onglet **Documents**.",
                "sources": [],
                "images_associees": [],
            }

        indexed_names = sorted({c["source"] for c in store._all_text_chunks()})
        prompt = (
            "Tu es MaintiDoc. Réponds UNIQUEMENT à partir des extraits documentaires ci-dessous, "
            "dans la langue de la question, et cite le nom du fichier et la page.\n\n"
            f"Fichiers indexés : {', '.join(indexed_names)}\n\n"
            f"Extraits retrouvés :\n{chr(10).join(ctx_blocks)}\n\n"
            f"Question : {state['demande']}"
        )
        answer = llm.invoke(prompt).content
        return {
            "reponse_finale": answer,
            "sources": sources,
            "images_associees": images,
        }

    def noeud_consulter_maintenance(state: MaintiDocState) -> dict:
        match = re.search(r"\b([A-Z]{2,5}-[A-Z0-9-]+)\b", state["demande"].upper())
        eq_id = match.group(1) if match else "IMP-CASA-01"
        hist = _call_mcp_or_local("get_equipment_history", {"equipment_id": eq_id}, db)
        tickets = _call_mcp_or_local("get_open_tickets", {"equipment_id": eq_id}, db)

        besoin_ticket = any(w in state["demande"].lower() for w in ("ticket", "créer", "creer", "ouvrir", "préparer", "preparer", "panne", "voyant"))
        if not besoin_ticket:
            rep = llm.invoke(
                f"Résume clairement pour le technicien l'historique et les tickets de {eq_id} :\n"
                f"Historique: {hist}\nTickets ouverts: {tickets}"
            ).content
            return {"equipment_id": eq_id, "historique": hist, "tickets_ouverts": tickets, "reponse_finale": rep}

        titre = f"Intervention {eq_id}"
        desc = state["demande"].strip()
        return {
            "equipment_id": eq_id,
            "historique": hist,
            "tickets_ouverts": tickets,
            "brouillon_ticket": {"equipment_id": eq_id, "title": titre, "description": desc},
        }

    def route_maintenance(state: MaintiDocState) -> Literal["attendre_approbation", "orchestrateur"]:
        return "attendre_approbation" if state.get("brouillon_ticket") and not state.get("reponse_finale") else "orchestrateur"

    def noeud_attendre_approbation(state: MaintiDocState) -> dict:
        brouillon = state["brouillon_ticket"]
        decision = interrupt({
            "message": "Approbation humaine requise avant création du ticket.",
            "brouillon": brouillon,
            "historique": state.get("historique", ""),
            "tickets_ouverts": state.get("tickets_ouverts", ""),
        })
        approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
        return {"approuve": approved}

    def noeud_enregistrer_ticket(state: MaintiDocState) -> dict:
        brouillon = state["brouillon_ticket"]
        if not state.get("approuve"):
            return {
                "reponse_finale": (
                    f"Création du ticket annulée par l'utilisateur pour **{brouillon['equipment_id']}**.\n\n"
                    f"Historique consulté : `{state.get('historique')}`"
                )
            }
        user_id = state.get("user_id") or "technicien"
        token = compute_approval_token(
            brouillon["equipment_id"], brouillon["title"], brouillon["description"], user_id=user_id
        )
        res = _call_mcp_or_local(
            "create_ticket",
            {
                "equipment_id": brouillon["equipment_id"],
                "title": brouillon["title"],
                "description": brouillon["description"],
                "approval_token": token,
                "user_id": user_id,
            },
            db,
        )
        return {
            "reponse_finale": (
                f"Ticket enregistré avec approbation humaine pour **{brouillon['equipment_id']}** :\n"
                f"```json\n{res}\n```"
            )
        }

    g = StateGraph(MaintiDocState)
    g.add_node("orchestrateur", noeud_orchestrateur)
    g.add_node("agent_documentaire", noeud_documentaire)
    g.add_node("consulter_maintenance", noeud_consulter_maintenance)
    g.add_node("attendre_approbation", noeud_attendre_approbation)
    g.add_node("enregistrer_ticket", noeud_enregistrer_ticket)

    g.add_edge(START, "orchestrateur")
    g.add_conditional_edges("orchestrateur", route_orchestrateur)
    g.add_edge("agent_documentaire", "orchestrateur")
    g.add_conditional_edges("consulter_maintenance", route_maintenance)
    g.add_edge("attendre_approbation", "enregistrer_ticket")
    g.add_edge("enregistrer_ticket", "orchestrateur")

    return g.compile(checkpointer=InMemorySaver()), store, db, llm_label
