import hashlib
import hmac
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src.config import MAINTENANCE_DB_PATH, MAINTIDOC_SECRET


def compute_approval_token(
    equipment_id: str,
    title: str,
    description: str,
    user_id: str = "technicien",
    secret: str = MAINTIDOC_SECRET,
) -> str:
    """Calcule un jeton HMAC-SHA256 lié au contenu exact du ticket et à l'utilisateur."""
    payload = f"{equipment_id.upper()}|{title.strip()}|{description.strip()}|{user_id.strip()}"
    return hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_approval_token(
    approval_token: str,
    equipment_id: str,
    title: str,
    description: str,
    user_id: str = "technicien",
    secret: str = MAINTIDOC_SECRET,
) -> bool:
    expected = compute_approval_token(equipment_id, title, description, user_id, secret)
    return hmac.compare_digest(approval_token.strip(), expected)


class MaintenanceDB:
    """Base SQLite pour l'historique d'interventions et les tickets (avec idempotence)."""

    def __init__(self, db_path: Path = MAINTENANCE_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    equipment_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    action TEXT NOT NULL,
                    technician TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    equipment_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE NOT NULL
                )
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]
            if count == 0:
                conn.executemany(
                    "INSERT INTO history (equipment_id, date, action, technician) VALUES (?, ?, ?, ?)",
                    [
                        ("IMP-CASA-01", "2026-10-12", "Nettoyage rouleau d'entraînement papier", "A. Bennani"),
                        ("IMP-CASA-01", "2026-11-28", "Remplacement cartouche toner noir", "S. Idrissi"),
                        ("PX-200", "2026-11-05", "Réinitialisation voyant bourrage arrière", "M. Ouallal"),
                        ("COMP-RABAT-02", "2026-12-01", "Contrôle pression et purge filtre air", "K. Tazi"),
                    ],
                )
                conn.execute(
                    """
                    INSERT INTO tickets (equipment_id, title, description, status, created_by, created_at, idempotency_key)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "IMP-CASA-01",
                        "Bruit anormal bac papier",
                        "Léger grincement lors de l'impression recto-verso.",
                        "ouvert",
                        "systeme",
                        "2026-12-10T09:00:00Z",
                        "seed-imp-casa-01",
                    ),
                )
            conn.commit()

    def get_history(self, equipment_id: str) -> list[dict]:
        eq = equipment_id.strip().upper()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT date, action, technician FROM history WHERE equipment_id = ? ORDER BY date DESC",
                (eq,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_open_tickets(self, equipment_id: str) -> list[dict]:
        eq = equipment_id.strip().upper()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, description, status, created_by, created_at FROM tickets WHERE equipment_id = ? AND status = 'ouvert' ORDER BY id DESC",
                (eq,),
            ).fetchall()
        return [dict(r) for r in rows]

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        user_id: str = "technicien",
    ) -> dict:
        eq = equipment_id.strip().upper()
        if not verify_approval_token(approval_token, eq, title, description, user_id):
            raise PermissionError("Jeton d'approbation invalide ou non lié au contenu exact / utilisateur.")

        idem_key = hashlib.sha256(
            f"{eq}|{title.strip()}|{description.strip()}".encode("utf-8")
        ).hexdigest()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, equipment_id, title, status FROM tickets WHERE idempotency_key = ?",
                (idem_key,),
            ).fetchone()
            if existing:
                return {"duplicate": True, **dict(existing)}

            now = datetime.now(timezone.utc).isoformat()
            cur = conn.execute(
                """
                INSERT INTO tickets (equipment_id, title, description, status, created_by, created_at, idempotency_key)
                VALUES (?, ?, ?, 'ouvert', ?, ?, ?)
                """,
                (eq, title.strip(), description.strip(), user_id.strip(), now, idem_key),
            )
            conn.commit()
            return {"duplicate": False, "id": cur.lastrowid, "equipment_id": eq, "title": title.strip(), "status": "ouvert"}
