from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional


@dataclass
class Match:
    """Correspond à la table t_match."""

    player_a_id: int
    player_b_id: int
    id: Optional[int] = None
    winner_id: Optional[int] = None
    categorie_id: Optional[int] = None
    match_format_id: Optional[int] = None
    match_date: Optional[date] = None
    court_id: Optional[int] = None
    club_id: Optional[int] = None
    tournament_id: Optional[int] = None
    location: Optional[str] = None
    status: Optional[str] = None
    stat_profile_id: Optional[int] = None

    # Règles du match (alignées sur les défauts SQL)
    sets_to_win: Optional[int] = None
    games_to_win_set: Optional[int] = None
    games_difference_to_win_set: int = 2
    tie_break_enabled: bool = True
    tie_break_trigger_games: Optional[int] = None
    tie_break_points: int = 7
    tie_break_difference: int = 2
    no_ad: bool = False
    no_let: bool = False
    super_tie_break_last_set: bool = False
    super_tie_break_points: int = 10
    super_tie_break_difference: int = 2

    # Horaires
    scheduled_start_time: Optional[datetime] = None
    actual_start_time: Optional[datetime] = None
    actual_end_time: Optional[datetime] = None

    created_by_user_id: Optional[int] = None
    notes: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if self.player_a_id == self.player_b_id:
            raise ValueError("player_a_id et player_b_id doivent être différents.")

            