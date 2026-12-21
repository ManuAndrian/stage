import hashlib
import hmac
import os
import secrets
import sys
from pathlib import Path
from typing import Callable, Optional

import psycopg

_RACINE = str(Path(__file__).resolve().parents[3])
if _RACINE not in sys.path:
    sys.path.insert(0, _RACINE)

from bdd.conn.db_connexion import get_connection  # noqa: E402
from Entity.Utilisateur.Repository.UtilisateurRepository import (  # noqa: E402
    UtilisateurRepository,
)
from Entity.Utilisateur.Utilisateur import Utilisateur  # noqa: E402

_ALGO = "pbkdf2_sha256"
_ITERATIONS = 200_000


def hash_mot_de_passe(mot_de_passe: str) -> str:
    """Hache un mot de passe : 'pbkdf2_sha256$<iter>$<sel_hex>$<hash_hex>'."""
    sel = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(_ALGO.split("_")[-1], mot_de_passe.encode(),
                             bytes.fromhex(sel), _ITERATIONS)
    return f"{_ALGO}${_ITERATIONS}${sel}${dk.hex()}"


def _verifier_mot_de_passe(mot_de_passe: str, stored: str) -> bool:
    try:
        algo, iters, sel, h = stored.split("$")
        if algo != _ALGO:
            return False
        dk = hashlib.pbkdf2_hmac("sha256", mot_de_passe.encode(),
                                 bytes.fromhex(sel), int(iters))
        return hmac.compare_digest(dk.hex(), h)
    except (ValueError, AttributeError):
        return False


class AuthService:
    """Authentification des utilisateurs (t_utilisateur + rôles)."""

    def __init__(
        self,
        connection_factory: Callable[[], psycopg.Connection] = get_connection,
    ) -> None:
        self.utilisateurs = UtilisateurRepository(connection_factory)

    def login(self, email: str, mot_de_passe: str) -> Optional[Utilisateur]:
        """Retourne l'utilisateur si email + mot de passe sont valides, sinon None."""
        u = self.utilisateurs.get_par_email(email)
        if u is None or not u.active or not u.password_hash:
            return None
        if not _verifier_mot_de_passe(mot_de_passe, u.password_hash):
            return None
        return u
