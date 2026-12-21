import sys
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, status

# Permet d'exécuter l'API depuis n'importe quel dossier de travail
_RACINE = str(Path(__file__).resolve().parents[2])
if _RACINE not in sys.path:
    sys.path.insert(0, _RACINE)

from bdd.conn.db_connexion import get_connection  # noqa: E402
from api.schema.Joueur import JoueurCreate, JoueurOut, JoueurUpdate  # noqa: E402
from Entity.Service.Joueur_Service import (  # noqa: E402

    creer_joueur,
    get_joueur,
    lister_joueurs,
    modifier_joueur,
    supprimer_joueur,
)

router = APIRouter(prefix="/api/joueurs", tags=["Joueurs"])


@router.post("", response_model=JoueurOut, status_code=status.HTTP_201_CREATED)
def api_creer_joueur(payload: JoueurCreate) -> JoueurOut:
    """Crée un joueur en base."""
    try:
        joueur = creer_joueur(get_connection, data=payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return JoueurOut.model_validate(joueur)


@router.get("", response_model=List[JoueurOut])
def api_lister_joueurs() -> List[JoueurOut]:
    """Liste tous les joueurs."""
    joueurs = lister_joueurs(get_connection)
    return [JoueurOut.model_validate(j) for j in joueurs]


@router.get("/{joueur_id}", response_model=JoueurOut)
def api_get_joueur(joueur_id: int) -> JoueurOut:
    """Récupère un joueur par son id."""
    joueur = get_joueur(joueur_id, get_connection)
    if joueur is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Joueur introuvable")
    return JoueurOut.model_validate(joueur)


@router.patch("/{joueur_id}", response_model=JoueurOut)
def api_modifier_joueur(joueur_id: int, payload: JoueurUpdate) -> JoueurOut:
    """Met à jour partiellement un joueur."""
    try:
        joueur = modifier_joueur(joueur_id, payload, get_connection)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if joueur is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Joueur introuvable")
    return JoueurOut.model_validate(joueur)


@router.delete("/{joueur_id}", status_code=status.HTTP_204_NO_CONTENT)
def api_supprimer_joueur(joueur_id: int) -> None:
    """Supprime un joueur par son id."""
    deleted = supprimer_joueur(joueur_id, get_connection)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Joueur introuvable")