from datetime import date
from typing import Callable, List, Optional
import psycopg

from Entity.Tournoi import Tournoi
from Entity.Repository.Tournoi_Repository import TournoiRepository


def _build_repo(connection_factory: Callable[[], psycopg.Connection]) -> TournoiRepository:
    return TournoiRepository(connection_factory)


def creer_tournoi(
    connection_factory: Callable[[], psycopg.Connection],
    *,
    nom: Optional[str] = None,
    lieu: Optional[str] = None,
    date_debut: Optional[date] = None,
    date_fin: Optional[date] = None,
) -> Tournoi:
    tournoi = Tournoi(
        nom=nom,
        lieu=lieu,
        date_debut=date_debut,
        date_fin=date_fin,
    )
    repo = _build_repo(connection_factory)
    new_id = repo.inserer(tournoi)
    tournoi.id = new_id
    return tournoi

def get_tournoi(
    tournoi_id: int,
    connection_factory: Callable[[], psycopg.Connection],
) -> Optional[Tournoi]:
    return _build_repo(connection_factory).get_by_id(tournoi_id)


def lister_tournois(
    connection_factory: Callable[[], psycopg.Connection],
) -> List[Tournoi]:
    return _build_repo(connection_factory).lister_tous()


def modifier_tournoi(
    tournoi_id: int,
    connection_factory: Callable[[], psycopg.Connection],
    *,
    nom: Optional[str] = None,
    lieu: Optional[str] = None,
    date_debut: Optional[date] = None,
    date_fin: Optional[date] = None,
) -> Optional[Tournoi]:
    repo = _build_repo(connection_factory)
    existant = repo.get_by_id(tournoi_id)
    if existant is None:
        return None

    if nom is not None:
        existant.nom = nom
    if lieu is not None:
        existant.lieu = lieu
    if date_debut is not None:
        existant.date_debut = date_debut
    if date_fin is not None:
        existant.date_fin = date_fin

    existant.__post_init__()

    sql = """
        UPDATE t_tournoi
        SET nom = %s, lieu = %s, date_debut = %s, date_fin = %s
        WHERE id = %s;
    """
    with connection_factory() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    existant.nom,
                    existant.lieu,
                    existant.date_debut,
                    existant.date_fin,
                    tournoi_id,
                ),
            )
        conn.commit()

    return repo.get_by_id(tournoi_id)


def supprimer_tournoi(
    tournoi_id: int,
    connection_factory: Callable[[], psycopg.Connection],
) -> bool:
    sql = "DELETE FROM t_tournoi WHERE id = %s;"
    with connection_factory() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (tournoi_id,))
            deleted = cur.rowcount > 0
        conn.commit()
    return deleted