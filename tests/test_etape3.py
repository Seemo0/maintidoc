import json
import pytest
from langgraph.types import Command

from src.agent.orchestrator import build_maintidoc_orchestrator
from src.mcp.maintenance_db import MaintenanceDB, compute_approval_token


def test_maintenance_db_approval_and_idempotency(tmp_path):
    db = MaintenanceDB(db_path=tmp_path / "maint.db")
    assert len(db.get_history("IMP-CASA-01")) >= 2
    assert len(db.get_open_tickets("IMP-CASA-01")) >= 1

    with pytest.raises(PermissionError):
        db.create_ticket("IMP-CASA-01", "Titre", "Desc", "bad-token", user_id="mohamed")

    token = compute_approval_token("IMP-CASA-01", "Panne rouleau", "Bourrage fréquent", user_id="mohamed")
    t1 = db.create_ticket("IMP-CASA-01", "Panne rouleau", "Bourrage fréquent", token, user_id="mohamed")
    t2 = db.create_ticket("IMP-CASA-01", "Panne rouleau", "Bourrage fréquent", token, user_id="mohamed")
    assert t1["duplicate"] is False
    assert t2["duplicate"] is True
    assert t1["id"] == t2["id"]


def test_orchestrator_hitl_ticket_flow(tmp_path):
    db = MaintenanceDB(db_path=tmp_path / "orch.db")
    orch, _, _, _ = build_maintidoc_orchestrator(db=db)
    cfg = {"configurable": {"thread_id": "test-hitl-approve"}}

    paused = orch.invoke(
        {
            "demande": "IMP-CASA-01 a un bourrage, préparer un ticket",
            "image_path": None,
            "user_id": "mohamed",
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
    assert "__interrupt__" in paused
    res = orch.invoke(Command(resume={"approved": True}), config=cfg)
    assert "Ticket enregistré" in res["reponse_finale"]
    assert '"duplicate": false' in res["reponse_finale"]

    # Test annulation
    cfg_cancel = {"configurable": {"thread_id": "test-hitl-cancel"}}
    orch.invoke(
        {
            "demande": "PX-200 affiche un voyant orange, ouvrir un ticket",
            "image_path": None,
            "user_id": "mohamed",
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
        config=cfg_cancel,
    )
    cancelled = orch.invoke(Command(resume={"approved": False}), config=cfg_cancel)
    assert "annulée" in cancelled["reponse_finale"]
