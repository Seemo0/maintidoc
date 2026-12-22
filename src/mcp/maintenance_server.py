import json
from mcp.server.fastmcp import FastMCP
from src.mcp.maintenance_db import MaintenanceDB

db = MaintenanceDB()
mcp = FastMCP("MaintiDocMaintenance", host="127.0.0.1", port=24002)


@mcp.tool()
def get_equipment_history(equipment_id: str) -> str:
    """Retourne l'historique des interventions pour un équipement donné (ex: IMP-CASA-01)."""
    rows = db.get_history(equipment_id)
    if not rows:
        return f"Aucun historique trouvé pour {equipment_id.upper()}."
    return json.dumps({"equipment_id": equipment_id.upper(), "history": rows}, ensure_ascii=False)


@mcp.tool()
def get_open_tickets(equipment_id: str) -> str:
    """Retourne les tickets ouverts pour un équipement donné."""
    rows = db.get_open_tickets(equipment_id)
    return json.dumps({"equipment_id": equipment_id.upper(), "open_tickets": rows}, ensure_ascii=False)


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    user_id: str = "technicien",
) -> str:
    """Crée un ticket de maintenance après vérification du jeton d'approbation humaine et d'idempotence."""
    res = db.create_ticket(
        equipment_id=equipment_id,
        title=title,
        description=description,
        approval_token=approval_token,
        user_id=user_id,
    )
    return json.dumps(res, ensure_ascii=False)


if __name__ == "__main__":
    print("Serveur MCP Maintenance démarré sur http://127.0.0.1:24002/mcp")
    mcp.run(transport="streamable-http")
