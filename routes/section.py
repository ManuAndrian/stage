import sys
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, status
import psycopg

_RACINE = str(Path(__file__).resolve().parents[2])
if _RACINE not in sys.path:
    sys.path.insert(0, _RACINE)

from api.schemas.section import SectionCreate, SectionOut, SectionUpdate  # noqa: E402
from bdd.conn.db_connexion import get_connection  # noqa: E402
from services.section_service import (  # noqa: E402
    creer_section,
    get_section,
    lister_sections,
    modifier_section,
    supprimer_section,
)

router = APIRouter(prefix="/api/sections", tags=["Sections"])


@router.post("", response_model=SectionOut, status_code=status.HTTP_201_CREATED)
def api_creer_section(payload: SectionCreate) -> SectionOut:
    try:
        section = creer_section(get_connection, payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except psycopg.IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Ligue introuvable ou contrainte d'intégrité violée.",
        ) from exc
    return SectionOut.model_validate(section)


@router.get("", response_model=List[SectionOut])
def api_lister_sections(league_id: Optional[int] = Query(default=None, gt=0)) -> List[SectionOut]:
    sections = lister_sections(get_connection, league_id=league_id)
    return [SectionOut.model_validate(s) for s in sections]


@router.get("/{section_id}", response_model=SectionOut)
def api_get_section(section_id: int) -> SectionOut:
    section = get_section(section_id, get_connection)
    if section is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Section introuvable")
    return SectionOut.model_validate(section)


@router.patch("/{section_id}", response_model=SectionOut)
def api_modifier_section(section_id: int, payload: SectionUpdate) -> SectionOut:
    try:
        section = modifier_section(section_id, payload, get_connection)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except psycopg.IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Ligue introuvable ou contrainte d'intégrité violée.",
        ) from exc

    if section is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Section introuvable")
    return SectionOut.model_validate(section)


@router.delete("/{section_id}", status_code=status.HTTP_204_NO_CONTENT)
def api_supprimer_section(section_id: int) -> None:
    deleted = supprimer_section(section_id, get_connection)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Section introuvable")