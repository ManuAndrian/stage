from typing import List
from fastapi import APIRouter, HTTPException, status

from api.schemas.set import SetCreate, SetOut, SetUpdate
from bdd.conn.db_connexion import get_connection
from services.tennis_service import TennisService  # adapte le chemin selon ton dossier services

router = APIRouter(prefix="/api/sets", tags=["Sets"])
service = TennisService(get_connection)


@router.post("", response_model=SetOut, status_code=status.HTTP_201_CREATED)
def api_ouvrir_set(payload: SetCreate):
    """Ouvre un nouveau set pour un match."""
    s = service.ouvrir_set(
        match_id=payload.match_id,
        set_number=payload.set_number,
        notes=payload.notes,
    )
    if payload.player_a_games != 0 or payload.player_b_games != 0:
        service.enregistrer_score_set(s.id, payload.player_a_games, payload.player_b_games)
        s.player_a_games = payload.player_a_games
        s.player_b_games = payload.player_b_games
    return s


@router.get("", response_model=List[SetOut])
def api_lister_sets():
    """Liste tous les sets (si l'attribut sets expose une méthode de listing)."""
    if hasattr(service.sets, "lister_tous"):
        return service.sets.lister_tous()
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Méthode de listing non implémentée sur SetRepository",
    )


@router.get("/{set_id}", response_model=SetOut)
def api_get_set(set_id: int):
    """Récupère un set par son id."""
    if not hasattr(service.sets, "get_by_id"):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Méthode get_by_id non implémentée sur SetRepository",
        )
    s = service.sets.get_by_id(set_id)
    if s is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Set introuvable")
    return s


@router.patch("/{set_id}", response_model=SetOut)
def api_modifier_set(set_id: int, payload: SetUpdate):
    """Met à jour le score en jeux ou les infos d'un set."""
    if not hasattr(service.sets, "get_by_id"):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Méthode get_by_id non implémentée sur SetRepository",
        )
    s = service.sets.get_by_id(set_id)
    if s is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Set introuvable")

    if payload.player_a_games is not None or payload.player_b_games is not None:
        new_a = payload.player_a_games if payload.player_a_games is not None else s.player_a_games
        new_b = payload.player_b_games if payload.player_b_games is not None else s.player_b_games
        service.enregistrer_score_set(set_id, new_a, new_b)

    updates = payload.model_dump(exclude_unset=True)
    for champ, valeur in updates.items():
        if hasattr(s, champ):
            setattr(s, champ, valeur)

    return service.sets.get_by_id(set_id)


@router.delete("/{set_id}", status_code=status.HTTP_204_NO_CONTENT)
def api_supprimer_set(set_id: int):
    """Supprime un set par son id."""
    sql = "DELETE FROM t_set WHERE id = %s;"
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (set_id,))
            deleted = cur.rowcount > 0
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Set introuvable")