import sys
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, status

_RACINE = str(Path(__file__).resolve().parents[2])
if _RACINE not in sys.path:
    sys.path.insert(0, _RACINE)

from bdd.conn.db_connexion import get_connection  # noqa: E402
from api.schema.Categorie import CategorieCreate, CategorieOut, CategorieUpdate  # noqa: E402
from Entity.Service.Categorie_Service import (  # noqa: E402
    creer_categorie,
    get_categorie,
    lister_categories,
    modifier_categorie,
    supprimer_categorie,
)

router = APIRouter(prefix="/api/categories", tags=["Categories"])


@router.post("", response_model=CategorieOut, status_code=status.HTTP_201_CREATED)
def api_creer_categorie(payload: CategorieCreate) -> CategorieOut:
    try:
        categorie = creer_categorie(get_connection, **payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return CategorieOut.model_validate(categorie)


@router.get("", response_model=List[CategorieOut])
def api_lister_categories() -> List[CategorieOut]:
    return [CategorieOut.model_validate(c) for c in lister_categories(get_connection)]


@router.get("/{categorie_id}", response_model=CategorieOut)
def api_get_categorie(categorie_id: int) -> CategorieOut:
    categorie = get_categorie(categorie_id, get_connection)
    if categorie is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Catégorie introuvable")
    return CategorieOut.model_validate(categorie)


@router.patch("/{categorie_id}", response_model=CategorieOut)
def api_modifier_categorie(categorie_id: int, payload: CategorieUpdate) -> CategorieOut:
    try:
        categorie = modifier_categorie(
            categorie_id, get_connection, **payload.model_dump(exclude_unset=True)
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if categorie is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Catégorie introuvable")
    return CategorieOut.model_validate(categorie)


@router.delete("/{categorie_id}", status_code=status.HTTP_204_NO_CONTENT)
def api_supprimer_categorie(categorie_id: int) -> None:
    if not supprimer_categorie(categorie_id, get_connection):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Catégorie introuvable")