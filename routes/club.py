import sys
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, status

_RACINE = str(Path(__file__).resolve().parents[2])
if _RACINE not in sys.path:
    sys.path.insert(0, _RACINE)

from bdd.conn.db_connexion import get_connection  # noqa: E402
from api.schema.Club import ClubCreate, ClubOut, ClubUpdate  # noqa: E402
from Entity.Service.Club_Service import (  # noqa: E402
    creer_club,
    get_club,
    lister_clubs,
    modifier_club,
    supprimer_club,
)

router = APIRouter(prefix="/api/clubs", tags=["Clubs"])


@router.post("", response_model=ClubOut, status_code=status.HTTP_201_CREATED)
def api_creer_club(payload: ClubCreate) -> ClubOut:
    try:
        club = creer_club(get_connection, **payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return ClubOut.model_validate(club)


@router.get("", response_model=List[ClubOut])
def api_lister_clubs() -> List[ClubOut]:
    return [ClubOut.model_validate(c) for c in lister_clubs(get_connection)]


@router.get("/{club_id}", response_model=ClubOut)
def api_get_club(club_id: int) -> ClubOut:
    club = get_club(club_id, get_connection)
    if club is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Club introuvable")
    return ClubOut.model_validate(club)


@router.patch("/{club_id}", response_model=ClubOut)
def api_modifier_club(club_id: int, payload: ClubUpdate) -> ClubOut:
    try:
        club = modifier_club(
            club_id, get_connection, **payload.model_dump(exclude_unset=True)
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if club is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Club introuvable")
    return ClubOut.model_validate(club)


@router.delete("/{club_id}", status_code=status.HTTP_204_NO_CONTENT)
def api_supprimer_club(club_id: int) -> None:
    if not supprimer_club(club_id, get_connection):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Club introuvable")