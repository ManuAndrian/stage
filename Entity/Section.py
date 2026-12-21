from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Section:
    name: str
    league_id: int
    acronym: Optional[str] = None
    notes: Optional[str] = None
    id: Optional[int] = None
    created_at: Optional[datetime] = None

    def __post_init__(self) -> None:
        self.name = (self.name or "").strip()
        if not self.name:
            raise ValueError("Le nom de la section est obligatoire.")
        if self.acronym is not None:
            self.acronym = self.acronym.strip() or None
        if self.notes is not None:
            self.notes = self.notes.strip() or None
        if self.league_id is None or self.league_id <= 0:
            raise ValueError("league_id doit être un entier positif.")