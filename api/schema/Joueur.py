from datetime import date
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class JoueurCreate(BaseModel):
    first_name: str = Field(..., min_length=1, max_length=100)
    last_name: str = Field(..., min_length=1, max_length=100)
    gender: Optional[str] = Field(default=None, max_length=20)
    birth_date: Optional[date] = None
    phone: Optional[str] = Field(default=None, max_length=30)
    email: Optional[str] = Field(default=None, max_length=150)
    address: Optional[str] = Field(default=None, max_length=255)
    nationality: Optional[str] = Field(default=None, max_length=100)
    categorie_id: Optional[int] = None
    club_id: Optional[int] = None
    father: Optional[str] = Field(default=None, max_length=150)
    father_phone: Optional[str] = Field(default=None, max_length=30)
    father_email: Optional[str] = Field(default=None, max_length=150)
    mother: Optional[str] = Field(default=None, max_length=150)
    mother_phone: Optional[str] = Field(default=None, max_length=30)
    mother_email: Optional[str] = Field(default=None, max_length=150)
    notes: Optional[str] = None


class JoueurUpdate(BaseModel):
    first_name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    last_name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    gender: Optional[str] = Field(default=None, max_length=20)
    birth_date: Optional[date] = None
    phone: Optional[str] = Field(default=None, max_length=30)
    email: Optional[str] = Field(default=None, max_length=150)
    address: Optional[str] = Field(default=None, max_length=255)
    nationality: Optional[str] = Field(default=None, max_length=100)
    categorie_id: Optional[int] = None
    club_id: Optional[int] = None
    father: Optional[str] = Field(default=None, max_length=150)
    father_phone: Optional[str] = Field(default=None, max_length=30)
    father_email: Optional[str] = Field(default=None, max_length=150)
    mother: Optional[str] = Field(default=None, max_length=150)
    mother_phone: Optional[str] = Field(default=None, max_length=30)
    mother_email: Optional[str] = Field(default=None, max_length=150)
    notes: Optional[str] = None


class JoueurOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    gender: Optional[str] = None
    birth_date: Optional[date] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    address: Optional[str] = None
    nationality: Optional[str] = None
    categorie_id: Optional[int] = None
    club_id: Optional[int] = None
    father: Optional[str] = None
    father_phone: Optional[str] = None
    father_email: Optional[str] = None
    mother: Optional[str] = None
    mother_phone: Optional[str] = None
    mother_email: Optional[str] = None
    notes: Optional[str] = None