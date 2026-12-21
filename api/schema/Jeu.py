from datetime import datetime
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class JeuCreate(BaseModel):
    """Entrée pour ouvrir / créer un jeu dans un set."""

    set_id: int
    game_number: int = Field(..., ge=1)
    server_id: Optional[int] = None
    player_a_points: int = Field(default=0, ge=0)
    player_b_points: int = Field(default=0, ge=0)
    is_tie_break: bool = False
    notes: Optional[str] = None


class JeuUpdate(BaseModel):
    """Mise à jour partielle d'un jeu (points en cours ou clôture)."""

    server_id: Optional[int] = None
    player_a_points: Optional[int] = Field(default=None, ge=0)
    player_b_points: Optional[int] = Field(default=None, ge=0)
    is_tie_break: Optional[bool] = None
    winner_id: Optional[int] = None
    final_score_a: Optional[str] = Field(default=None, max_length=20)
    final_score_b: Optional[str] = Field(default=None, max_length=20)
    ended_at: Optional[datetime] = None
    notes: Optional[str] = None


class JeuOut(BaseModel):
    """Sortie JSON d'un jeu."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    set_id: int
    game_number: int
    server_id: Optional[int] = None
    player_a_points: int = 0
    player_b_points: int = 0
    is_tie_break: bool = False
    winner_id: Optional[int] = None
    final_score_a: Optional[str] = None
    final_score_b: Optional[str] = None
    ended_at: Optional[datetime] = None
    notes: Optional[str] = None