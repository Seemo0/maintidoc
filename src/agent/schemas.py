from typing import Literal
from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    document: str = Field(description="Nom du fichier PDF source")
    page: int = Field(description="Numéro de page dans le document")
    extrait: str = Field(default="", description="Court extrait justificatif")


class MaintiDocResponse(BaseModel):
    reponse: str = Field(description="Réponse technique claire et sourcée pour le technicien")
    sources: list[SourceCitation] = Field(default_factory=list, description="Références documentaires vérifiables")
    incertitude: Literal["faible", "moyenne", "elevee"] = Field(
        default="moyenne",
        description="Niveau d'incertitude de la réponse selon les sources retrouvées",
    )
    clarification_requise: str | None = Field(
        default=None,
        description="Question de clarification si la demande ou la photo est ambiguë",
    )
    images_associees: list[str] = Field(
        default_factory=list,
        description="Chemins vers les figures ou schémas extraits pertinents",
    )
