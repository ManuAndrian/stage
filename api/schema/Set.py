from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class SetCreate(BaseModel):
    """Entrée pour ouvrir / créer un set dans un match."""

    match_id: int
    set_number: int = Field(..., ge=1)
    player_a_games: int = Field(default=0, ge=0)
    player_b_games: int = Field(default=0, ge=0)
    notes: Optional[str] = None

class SetUpdate(BaseModel):
    """Mise à jour partielle d'un set (score en jeux, vainqueur, notes)."""

    player_a_games: Optional[int] = Field(default=None, ge=0)
    player_b_games: Optional[int] = Field(default=None, ge=0)
    winner_id: Optional[int] = None
    notes: Optional[str] = None

class SetOut(BaseModel):
    """Sortie JSON d'un set."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    match_id: int
    set_number: int
    player_a_games: int = 0
    player_b_games: int = 0
    winner_id: Optional[int] = None
    notes: Optional[str] = None