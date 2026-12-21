from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional

@dataclass
class Jeu:
    """Correspond à la table t_jeux."""

    set_id: int
    id: Optional[int] = None
    game_number: Optional[int] = None
    server_id: Optional[int] = None
    player_a_points: int = 0
    player_b_points: int = 0
    is_tie_break: bool = False
    winner_id: Optional[int] = None
    final_score_a: Optional[str] = None
    final_score_b: Optional[str] = None
    ended_at: Optional[datetime] = None
    notes: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if self.player_a_points < 0 or self.player_b_points < 0:
            raise ValueError("Le nombre de points ne peut pas être négatif.")