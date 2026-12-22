from fastapi import Depends, FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel

from src.agent.orchestrator import build_maintidoc_orchestrator
from src.api.auth import UserAccount, check_equipment_access, detect_prompt_injection, get_current_user
from src.mcp.maintenance_db import MaintenanceDB

app = FastAPI(title="MaintiDoc API", version="1.0.0")

_state = {"orch": None, "db": MaintenanceDB()}


def _get_orch():
    if _state["orch"] is None:
        orch, _, db, _ = build_maintidoc_orchestrator(db=_state["db"])
        _state["orch"] = orch
        _state["db"] = db
    return _state["orch"], _state["db"]


class AskRequest(BaseModel):
    question: str
    image_path: str | None = None
    thread_id: str = "api-session-1"


class DecisionRequest(BaseModel):
    thread_id: str = "api-session-1"
    approved: bool


@app.get("/health")
def health():
    return {"status": "ok", "service": "maintidoc-api"}


@app.get("/history/{equipment_id}")
def equipment_history(equipment_id: str, user: UserAccount = Depends(get_current_user)):
    check_equipment_access(user, equipment_id)
    return {"equipment_id": equipment_id.upper(), "history": _state["db"].get_history(equipment_id)}


@app.get("/tickets/{equipment_id}")
def open_tickets(equipment_id: str, user: UserAccount = Depends(get_current_user)):
    check_equipment_access(user, equipment_id)
    return {"equipment_id": equipment_id.upper(), "open_tickets": _state["db"].get_open_tickets(equipment_id)}


@app.post("/ask")
def ask(req: AskRequest, user: UserAccount = Depends(get_current_user)):
    if detect_prompt_injection(req.question):
        raise HTTPException(status_code=400, detail="Requête bloquée : tentative d'injection de prompt détectée.")

    orch, _ = _get_orch()
    cfg = {"configurable": {"thread_id": f"{user.user_id}:{req.thread_id}"}}
    res = orch.invoke(
        {
            "demande": req.question,
            "image_path": req.image_path,
            "user_id": user.user_id,
            "equipment_id": "",
            "categorie": "",
            "historique": "",
            "tickets_ouverts": "",
            "brouillon_ticket": None,
            "approuve": None,
            "reponse_finale": "",
            "sources": [],
            "images_associees": [],
        },
        config=cfg,
    )
    if "__interrupt__" in res:
        return {
            "status": "approval_required",
            "interrupt": res["__interrupt__"][0].value,
            "thread_id": req.thread_id,
        }
    return {
        "status": "completed",
        "categorie": res.get("categorie"),
        "reponse": res.get("reponse_finale"),
        "sources": res.get("sources", []),
        "images": res.get("images_associees", []),
    }


@app.post("/tickets/decision")
def decide_ticket(req: DecisionRequest, user: UserAccount = Depends(get_current_user)):
    orch, _ = _get_orch()
    cfg = {"configurable": {"thread_id": f"{user.user_id}:{req.thread_id}"}}
    res = orch.invoke(Command(resume={"approved": req.approved}), config=cfg)
    return {"status": "completed", "reponse": res.get("reponse_finale")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.server:app", host="127.0.0.1", port=8010, reload=False)
