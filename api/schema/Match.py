from datetime import date, datetime
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator

from api.schema.Categorie import CategorieOut
from api.schema.Club import ClubOut
from api.schema.Tournoi import TournoiOut


class MatchCreate(BaseModel):
    player_a_id: int
    player_b_id: int
    categorie_id: Optional[int] = None
    match_format_id: Optional[int] = None
    match_date: Optional[date] = None
    court_id: Optional[int] = None
    club_id: Optional[int] = None
    tournament_id: Optional[int] = None
    location: Optional[str] = Field(default=None, max_length=255)
    status: Optional[str] = Field(default="scheduled", max_length=50)
    stat_profile_id: Optional[int] = None

    # Règles du match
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

    scheduled_start_time: Optional[datetime] = None
    created_by_user_id: Optional[int] = None
    notes: Optional[str] = None

    @model_validator(mode="after")
    def verifier_joueurs_distincts(self) -> "MatchCreate":
        if self.player_a_id == self.player_b_id:
            raise ValueError("player_a_id et player_b_id doivent être différents.")
        return self


class MatchUpdate(BaseModel):
    winner_id: Optional[int] = None
    categorie_id: Optional[int] = None
    match_format_id: Optional[int] = None
    match_date: Optional[date] = None
    court_id: Optional[int] = None
    club_id: Optional[int] = None
    tournament_id: Optional[int] = None
    location: Optional[str] = Field(default=None, max_length=255)
    status: Optional[str] = Field(default=None, max_length=50)
    actual_start_time: Optional[datetime] = None
    actual_end_time: Optional[datetime] = None
    notes: Optional[str] = None


class MatchOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    player_a_id: int
    player_b_id: int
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

    scheduled_start_time: Optional[datetime] = None
    actual_start_time: Optional[datetime] = None
    actual_end_time: Optional[datetime] = None
    created_by_user_id: Optional[int] = None
    notes: Optional[str] = None
    created_at: datetime


class MatchDetailOut(MatchOut):
    categorie: Optional[CategorieOut] = None
    club: Optional[ClubOut] = None
    tournament: Optional[TournoiOut] = None


class MatchListeOut(BaseModel):
    match_id: int
    status: Optional[str] = None
    match_date: Optional[date] = None
    player_a_id: Optional[int] = None
    player_b_id: Optional[int] = None
    player_a: Optional[str] = None
    player_b: Optional[str] = None
    winner_id: Optional[int] = None