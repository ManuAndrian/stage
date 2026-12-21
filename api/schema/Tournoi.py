from datetime import date
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class TournoiCreate(BaseModel):
    nom: str = Field(..., min_length=1, max_length=150)
    lieu: Optional[str] = Field(default=None, max_length=255)
    date_debut: Optional[date] = None
    date_fin: Optional[date] = None


class TournoiUpdate(BaseModel):
    nom: Optional[str] = Field(default=None, min_length=1, max_length=150)
    lieu: Optional[str] = Field(default=None, max_length=255)
    date_debut: Optional[date] = None
    date_fin: Optional[date] = None


class TournoiOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    nom: Optional[str] = None
    lieu: Optional[str] = None
    date_debut: Optional[date] = None
    date_fin: Optional[date] = None