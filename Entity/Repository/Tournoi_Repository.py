from typing import Callable, List, Optional
import psycopg

from Entity.Tournoi import Tournoi


class TournoiRepository:
    """Accès aux données PostgreSQL pour la table t_tournoi."""

    def __init__(self, connection_factory: Callable[[], psycopg.Connection]) -> None:
        self._get_conn = connection_factory

    def inserer(self, tournoi: Tournoi) -> int:
        sql = """
            INSERT INTO t_tournoi (nom, lieu, date_debut, date_fin)
            VALUES (%s, %s, %s, %s)
            RETURNING id;
        """
        params = (
            tournoi.nom,
            tournoi.lieu,
            tournoi.date_debut,
            tournoi.date_fin,
        )

        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                new_id = cur.fetchone()[0]
            conn.commit()

        tournoi.id = new_id
        return new_id

    def get_by_id(self, tournoi_id: int) -> Optional[Tournoi]:
        sql = """
            SELECT id, nom, lieu, date_debut, date_fin
            FROM t_tournoi
            WHERE id = %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (tournoi_id,))
                row = cur.fetchone()

        if row is None:
            return None

        return Tournoi(
            id=row[0],
            nom=row[1],
            lieu=row[2],
            date_debut=row[3],
            date_fin=row[4],
        )

    def lister_tous(self) -> List[Tournoi]:
        sql = """
            SELECT id, nom, lieu, date_debut, date_fin
            FROM t_tournoi
            ORDER BY id ASC;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()

        return [
            Tournoi(
                id=r[0],
                nom=r[1],
                lieu=r[2],
                date_debut=r[3],
                date_fin=r[4],
            )
            for r in rows
        ]