from dataclasses import dataclass
from typing import Optional

GENRES = ("M", "F", "MIXTE")


@dataclass
class Categorie:
    id: Optional[int] = None
    code: Optional[str] = None
    label: Optional[str] = None
    gender: Optional[str] = None

    def __post_init__(self) -> None:
        for champ in ("code", "label", "gender"):
            v = getattr(self, champ)
            if isinstance(v, str):
                setattr(self, champ, v.strip() or None)
        if not self.code:
            raise ValueError("Le code de la catégorie est obligatoire")
        if self.gender and self.gender not in GENRES:
            raise ValueError(f"gender doit valoir : {', '.join(GENRES)}")