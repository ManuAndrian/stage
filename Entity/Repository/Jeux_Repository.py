from typing import Callable, List, Optional

import psycopg

from Entity.Jeu import Jeu


class JeuRepository:
    """Accès aux données PostgreSQL pour la table t_jeux."""

    def __init__(self, connection_factory: Callable[[], psycopg.Connection]) -> None:
        self._get_conn = connection_factory

    def inserer(self, jeu: Jeu) -> int:
        if not jeu.set_id:
            raise ValueError("jeu.set_id doit être renseigné avant d'insérer un Jeu.")

        sql = """
            INSERT INTO t_jeux (
                set_id, game_number, server_id,
                player_a_points, player_b_points,
                is_tie_break, winner_id, final_score_a, final_score_b, ended_at,
                notes, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id;
        """
        params = (
            jeu.set_id,
            jeu.game_number,
            jeu.server_id,
            jeu.player_a_points,
            jeu.player_b_points,
            jeu.is_tie_break,
            jeu.winner_id,
            jeu.final_score_a,
            jeu.final_score_b,
            jeu.ended_at,
            jeu.notes,
            jeu.created_at,
        )
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                new_id = cur.fetchone()[0]
            conn.commit()

        jeu.id = new_id
        return new_id

    def get_by_id(self, jeu_id: int) -> Optional[Jeu]:
        sql = """
            SELECT
                id, set_id, game_number, server_id,
                player_a_points, player_b_points,
                is_tie_break, winner_id, final_score_a, final_score_b, ended_at,
                notes, created_at
            FROM t_jeux
            WHERE id = %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (jeu_id,))
                row = cur.fetchone()

        if row is None:
            return None

        return Jeu(
            id=row[0],
            set_id=row[1],
            game_number=row[2],
            server_id=row[3],
            player_a_points=row[4],
            player_b_points=row[5],
            is_tie_break=row[6],
            winner_id=row[7],
            final_score_a=row[8],
            final_score_b=row[9],
            ended_at=row[10],
            notes=row[11],
            created_at=row[12],
        )

    def lister_par_set(self, set_id: int) -> List[Jeu]:
        sql = """
            SELECT
                id, set_id, game_number, server_id,
                player_a_points, player_b_points,
                is_tie_break, winner_id, final_score_a, final_score_b, ended_at,
                notes, created_at
            FROM t_jeux
            WHERE set_id = %s
            ORDER BY game_number ASC NULLS LAST, id ASC;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (set_id,))
                rows = cur.fetchall()

        return [
            Jeu(
                id=r[0],
                set_id=r[1],
                game_number=r[2],
                server_id=r[3],
                player_a_points=r[4],
                player_b_points=r[5],
                is_tie_break=r[6],
                winner_id=r[7],
                final_score_a=r[8],
                final_score_b=r[9],
                ended_at=r[10],
                notes=r[11],
                created_at=r[12],
            )
            for r in rows
        ]

    def mettre_a_jour_points(
        self,
        jeu_id: int,
        player_a_points: int,
        player_b_points: int,
    ) -> None:
        if player_a_points < 0 or player_b_points < 0:
            raise ValueError("Le nombre de points ne peut pas être négatif.")

        sql = """
            UPDATE t_jeux
            SET player_a_points = %s,
                player_b_points = %s
            WHERE id = %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (player_a_points, player_b_points, jeu_id))
            conn.commit()

    def terminer(
        self,
        jeu_id: int,
        winner_id: Optional[int],
        final_score_a: Optional[str] = None,
        final_score_b: Optional[str] = None,
        ended_at=None,
    ) -> None:
        sql = """
            UPDATE t_jeux
            SET winner_id = %s,
                final_score_a = COALESCE(%s, final_score_a),
                final_score_b = COALESCE(%s, final_score_b),
                ended_at = COALESCE(%s, NOW())
            WHERE id = %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (winner_id, final_score_a, final_score_b, ended_at, jeu_id))
            conn.commit()