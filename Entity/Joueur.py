from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional


@dataclass
class Joueur:
    """Correspond à la table t_joueur."""

    id: Optional[int] = None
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
    photo: Optional[bytes] = None
    notes: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
