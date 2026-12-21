from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional

@dataclass
class HistoriquePoint:
    """Une ligne d'historique de point liée à un jeu."""

    jeu_id: int
    point_number: int
    score_a: str
    score_b: str
    reason: str
    id: Optional[int] = None
    winner_id: Optional[int] = None
    frame_index: Optional[int] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if self.point_number <= 0:
            raise ValueError("point_number doit être supérieur ou égal à 1.")
        if not self.score_a or not self.score_b:
            raise ValueError("score_a et score_b sont obligatoires.")
        if not self.reason.strip():
            raise ValueError("reason est obligatoire.")