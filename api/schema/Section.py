from datetime import datetime
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class SectionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=150)
    acronym: Optional[str] = Field(default=None, max_length=30)
    league_id: int = Field(..., gt=0)
    notes: Optional[str] = None


class SectionUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=150)
    acronym: Optional[str] = Field(default=None, max_length=30)
    league_id: Optional[int] = Field(default=None, gt=0)
    notes: Optional[str] = None


class SectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    acronym: Optional[str] = None
    league_id: int
    notes: Optional[str] = None
    created_at: Optional[datetime] = None