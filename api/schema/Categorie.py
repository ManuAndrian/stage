from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

Genre = Literal["M", "F", "MIXTE"]


class CategorieCreate(BaseModel):
    code: str = Field(..., min_length=1, max_length=30)
    label: Optional[str] = Field(default=None, max_length=100)
    gender: Optional[Genre] = None


class CategorieUpdate(BaseModel):
    code: Optional[str] = Field(default=None, min_length=1, max_length=30)
    label: Optional[str] = Field(default=None, max_length=100)
    gender: Optional[Genre] = None


class CategorieOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    code: Optional[str] = None
    label: Optional[str] = None
    gender: Optional[str] = None