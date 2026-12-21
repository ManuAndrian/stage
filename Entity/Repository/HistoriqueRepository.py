from typing import Callable, List, Optional

import psycopg

from Entity.HistoriquePoint import HistoriquePoint

class HistoriquePointRepository:
    """Accès aux données PostgreSQL pour la table t_historique_points."""

    def __init__(self, connection_factory: Callable[[], psycopg.Connection]) -> None:
        self._get_conn = connection_factory

    def inserer(self, point: HistoriquePoint) -> int:
        if not point.jeu_id:
            raise ValueError("point.jeu_id doit être renseigné avant d'insérer un HistoriquePoint.")

        sql = """
            INSERT INTO t_historique_points (
                jeu_id, point_number, winner_id,
                score_a, score_b, reason,
                frame_index, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id;
        """
        params = (
            point.jeu_id,
            point.point_number,
            point.winner_id,
            point.score_a,
            point.score_b,
            point.reason,
            point.frame_index,
            point.created_at,
        )
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                new_id = cur.fetchone()[0]
            conn.commit()

        point.id = new_id
        return new_id

    def get_by_id(self, point_id: int) -> Optional[HistoriquePoint]:
        sql = """
            SELECT
                id, jeu_id, point_number, winner_id,
                score_a, score_b, reason,
                frame_index, created_at
            FROM t_historique_points
            WHERE id = %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (point_id,))
                row = cur.fetchone()

        if row is None:
            return None

        return HistoriquePoint(
            id=row[0],
            jeu_id=row[1],
            point_number=row[2],
            winner_id=row[3],
            score_a=row[4],
            score_b=row[5],
            reason=row[6],
            frame_index=row[7],
            created_at=row[8],
        )

    def lister_par_jeu(self, jeu_id: int) -> List[HistoriquePoint]:
        sql = """
            SELECT
                id, jeu_id, point_number, winner_id,
                score_a, score_b, reason,
                frame_index, created_at
            FROM t_historique_points
            WHERE jeu_id = %s
            ORDER BY point_number ASC, id ASC;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (jeu_id,))
                rows = cur.fetchall()

        return [
            HistoriquePoint(
                id=r[0],
                jeu_id=r[1],
                point_number=r[2],
                winner_id=r[3],
                score_a=r[4],
                score_b=r[5],
                reason=r[6],
                frame_index=r[7],
                created_at=r[8],
            )
            for r in rows
        ]