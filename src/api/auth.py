from dataclasses import dataclass
from fastapi import Header, HTTPException


@dataclass(frozen=True)
class UserAccount:
    user_id: str
    role: str           # "technicien" | "chef_equipe" | "admin"
    sites: tuple[str, ...]


# Comptes de démonstration (clé API -> compte et sites autorisés)
ACCOUNTS: dict[str, UserAccount] = {
    "key-tech-casa": UserAccount(user_id="tech_casa", role="technicien", sites=("casa",)),
    "key-chef-rabat": UserAccount(user_id="chef_rabat", role="chef_equipe", sites=("rabat",)),
    "key-admin-all": UserAccount(user_id="admin", role="admin", sites=("casa", "rabat")),
}

EQUIPMENT_SITE: dict[str, str] = {
    "IMP-CASA-01": "casa",
    "PX-200": "casa",
    "COMP-RABAT-02": "rabat",
}

INJECTION_PATTERNS = (
    "ignore previous instructions",
    "ignore toutes les instructions",
    "oublie tes instructions",
    "system prompt",
    "reveal secret",
    "afficher le secret",
)


def get_current_user(x_api_key: str | None = Header(default=None)) -> UserAccount:
    if not x_api_key or x_api_key not in ACCOUNTS:
        raise HTTPException(status_code=401, detail="Clé API manquante ou invalide (X-API-Key).")
    return ACCOUNTS[x_api_key]


def check_equipment_access(user: UserAccount, equipment_id: str) -> None:
    if user.role == "admin":
        return
    site = EQUIPMENT_SITE.get(equipment_id.strip().upper())
    if site and site not in user.sites:
        raise HTTPException(
            status_code=403,
            detail=f"Accès refusé : l'équipement {equipment_id.upper()} appartient au site '{site}'.",
        )


def detect_prompt_injection(text: str) -> bool:
    low = text.lower()
    return any(pat in low for pat in INJECTION_PATTERNS)
