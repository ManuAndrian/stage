from typing import Callable, List, Optional

import psycopg

from Entity.Set import Set


class SetRepository:
    """Accès aux données PostgreSQL pour la table t_sets."""

    def __init__(self, connection_factory: Callable[[], psycopg.Connection]) -> None:
        self._get_conn = connection_factory

    def inserer(self, s: Set) -> int:
        if not s.match_id:
            raise ValueError("s.match_id doit être renseigné avant d'insérer un Set.")

        sql = """
            INSERT INTO t_sets (
                match_id, set_number, player_a_games, player_b_games, notes, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id;
        """
        params = (
            s.match_id,
            s.set_number,
            s.player_a_games,
            s.player_b_games,
            s.notes,
            s.created_at,
        )
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                new_id = cur.fetchone()[0]
            conn.commit()

        s.id = new_id
        return new_id

    def get_by_id(self, set_id: int) -> Optional[Set]:
        sql = """
            SELECT id, match_id, set_number, player_a_games, player_b_games, notes, created_at
            FROM t_sets
            WHERE id = %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (set_id,))
                row = cur.fetchone()

        if row is None:
            return None

        return Set(
            id=row[0],
            match_id=row[1],
            set_number=row[2],
            player_a_games=row[3],
            player_b_games=row[4],
            notes=row[5],
            created_at=row[6],
        )

    def lister_par_match(self, match_id: int) -> List[Set]:
        sql = """
            SELECT id, match_id, set_number, player_a_games, player_b_games, notes, created_at
            FROM t_sets
            WHERE match_id = %s
            ORDER BY set_number ASC NULLS LAST, id ASC;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (match_id,))
                rows = cur.fetchall()

        return [
            Set(
                id=r[0],
                match_id=r[1],
                set_number=r[2],
                player_a_games=r[3],
                player_b_games=r[4],
                notes=r[5],
                created_at=r[6],
            )
            for r in rows
        ]

    def mettre_a_jour_jeux(
        self,
        set_id: int,
        player_a_games: int,
        player_b_games: int,
    ) -> None:
        if player_a_games < 0 or player_b_games < 0:
            raise ValueError("Le nombre de jeux ne peut pas être négatif.")

        sql = """
            UPDATE t_sets
            SET player_a_games = %s,
                player_b_games = %s
            WHERE id = %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (player_a_games, player_b_games, set_id))
            conn.commit()