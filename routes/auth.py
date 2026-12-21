import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException

# Permet d'exécuter l'API depuis n'importe quel dossier de travail
_RACINE = str(Path(__file__).resolve().parents[1])
if _RACINE not in sys.path:
    sys.path.insert(0, _RACINE)

from api.schemas import LoginRequest, LoginResponse, UtilisateurOut  # noqa: E402
from Entity.Utilisateur.Service.Auth_service import AuthService  # noqa: E402

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=LoginResponse)
def login(body: LoginRequest) -> LoginResponse:
    """Authentifie un utilisateur : retourne ses infos + rôles si OK, 401 sinon."""
    service: AuthService = AuthService()
    u = service.login(body.email, body.password)
    if u is None:
        raise HTTPException(status_code=401, detail="Email ou mot de passe incorrect")
    return LoginResponse(user=UtilisateurOut(
        id=u.id,
        first_name=u.first_name,
        last_name=u.last_name,
        email=u.email,
        roles=u.roles,
    ))
