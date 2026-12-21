from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional


@dataclass
class Utilisateur:
    """Compte de connexion (table t_utilisateur) avec ses rôles (t_utilisateur_roles/t_roles)."""

    email: str
    id: Optional[int] = None
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    phone: Optional[str] = None
    active: bool = True
    roles: List[str] = field(default_factory=list)
    password_hash: Optional[str] = None   # jamais exposé dans les réponses API
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
