from typing import List
from fastapi import APIRouter, HTTPException, status

from api.schemas.jeu import JeuCreate, JeuOut, JeuUpdate
from bdd.conn.db_connexion import get_connection
from services.tennis_service import TennisService  # adapte le chemin selon ton dossier services

router = APIRouter(prefix="/api/jeux", tags=["Jeux"])
service = TennisService(get_connection)


@router.post("", response_model=JeuOut, status_code=status.HTTP_201_CREATED)
def api_ouvrir_jeu(payload: JeuCreate):
    """Ouvre un nouveau jeu dans un set."""
    jeu = service.ouvrir_jeu(
        set_id=payload.set_id,
        game_number=payload.game_number,
        server_id=payload.server_id,
        is_tie_break=payload.is_tie_break,
        notes=payload.notes,
    )
    if payload.player_a_points != 0 or payload.player_b_points != 0:
        service.enregistrer_points_jeu(jeu.id, payload.player_a_points, payload.player_b_points)
        jeu.player_a_points = payload.player_a_points
        jeu.player_b_points = payload.player_b_points
    return jeu


@router.get("", response_model=List[JeuOut])
def api_lister_jeux():
    """Liste tous les jeux (si l'attribut jeux expose une méthode de listing)."""
    if hasattr(service.jeux, "lister_tous"):
        return service.jeux.lister_tous()
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Méthode de listing non implémentée sur JeuRepository",
    )


@router.get("/{jeu_id}", response_model=JeuOut)
def api_get_jeu(jeu_id: int):
    """Récupère un jeu par son id."""
    if not hasattr(service.jeux, "get_by_id"):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Méthode get_by_id non implémentée sur JeuRepository",
        )
    jeu = service.jeux.get_by_id(jeu_id)
    if jeu is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Jeu introuvable")
    return jeu


@router.patch("/{jeu_id}", response_model=JeuOut)
def api_modifier_jeu(jeu_id: int, payload: JeuUpdate):
    """Met à jour les points en cours ou clôture un jeu."""
    if not hasattr(service.jeux, "get_by_id"):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Méthode get_by_id non implémentée sur JeuRepository",
        )
    jeu = service.jeux.get_by_id(jeu_id)
    if jeu is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Jeu introuvable")

    if payload.player_a_points is not None or payload.player_b_points is not None:
        pts_a = payload.player_a_points if payload.player_a_points is not None else jeu.player_a_points
        pts_b = payload.player_b_points if payload.player_b_points is not None else jeu.player_b_points
        service.enregistrer_points_jeu(jeu_id, pts_a, pts_b)

    if payload.winner_id is not None or payload.ended_at is not None:
        service.terminer_jeu(
            jeu_id=jeu_id,
            winner_id=payload.winner_id,
            final_score_a=payload.final_score_a,
            final_score_b=payload.final_score_b,
        )

    updates = payload.model_dump(exclude_unset=True)
    for champ, valeur in updates.items():
        if hasattr(jeu, champ):
            setattr(jeu, champ, valeur)

    return service.jeux.get_by_id(jeu_id)


@router.delete("/{jeu_id}", status_code=status.HTTP_204_NO_CONTENT)
def api_supprimer_jeu(jeu_id: int):
    """Supprime un jeu par son id."""
    sql = "DELETE FROM t_jeu WHERE id = %s;"
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (jeu_id,))
            deleted = cur.rowcount > 0
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Jeu introuvable")