from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional


@dataclass
class Set:
    """Correspond à la table t_sets."""

    match_id: int
    id: Optional[int] = None
    set_number: Optional[int] = None
    player_a_games: int = 0
    player_b_games: int = 0
    notes: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if self.player_a_games < 0 or self.player_b_games < 0:
            raise ValueError("Le nombre de jeux ne peut pas être négatif.")

