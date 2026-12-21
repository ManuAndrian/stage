from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class ClubCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=150)
    acronym: Optional[str] = Field(default=None, max_length=20)
    city: Optional[str] = Field(default=None, max_length=100)
    court_count: Optional[int] = Field(default=None, ge=0)
    section_id: Optional[int] = None


class ClubUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=150)
    acronym: Optional[str] = Field(default=None, max_length=20)
    city: Optional[str] = Field(default=None, max_length=100)
    court_count: Optional[int] = Field(default=None, ge=0)
    section_id: Optional[int] = None


class ClubOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: Optional[str] = None
    acronym: Optional[str] = None
    city: Optional[str] = None
    court_count: Optional[int] = None
    section_id: Optional[int] = None