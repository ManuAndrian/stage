from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass
class Tournoi:
    """Correspond à la table t_tournoi."""

    id: Optional[int] = None
    nom: Optional[str] = None
    lieu: Optional[str] = None
    date_debut: Optional[date] = None
    date_fin: Optional[date] = None

    def __post_init__(self) -> None:
        if self.nom is not None:
            self.nom = self.nom.strip() or None
        if self.lieu is not None:
            self.lieu = self.lieu.strip() or None 