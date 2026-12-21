from dataclasses import dataclass
from typing import Optional


@dataclass
class Club:
    id: Optional[int] = None
    name: Optional[str] = None
    acronym: Optional[str] = None
    city: Optional[str] = None
    court_count: Optional[int] = None

    def __post_init__(self) -> None:
        for champ in ("name", "acronym", "city"):
            v = getattr(self, champ)
            if isinstance(v, str):
                setattr(self, champ, v.strip() or None)
        if not self.name:
            raise ValueError("Le nom du club est obligatoire")
        if self.court_count is not None and self.court_count < 0:
            raise ValueError("court_count doit être positif")