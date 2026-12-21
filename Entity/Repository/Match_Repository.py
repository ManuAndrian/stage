from typing import Callable, Optional

import psycopg

from Entity.Match import Match

class MatchRepository:
    """Accès aux données PostgreSQL pour la table t_match."""

    def __init__(self, connection_factory: Callable[[], psycopg.Connection]) -> None:
        self._get_conn = connection_factory

    def inserer(self, match: Match) -> int:
        sql = """
            INSERT INTO t_match (
                player_a_id, player_b_id, winner_id, categorie_id, match_format_id,
                match_date, court_id, club_id, tournament_id, location, status,
                stat_profile_id,
                sets_to_win, games_to_win_set, games_difference_to_win_set,
                tie_break_enabled, tie_break_trigger_games, tie_break_points,
                tie_break_difference, no_ad, no_let,
                super_tie_break_last_set, super_tie_break_points,
                super_tie_break_difference,
                scheduled_start_time, actual_start_time, actual_end_time,
                created_by_user_id, notes, created_at
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s,
                %s,
                %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s, %s,
                %s,
                %s, %s, %s,
                %s, %s, %s
            )
            RETURNING id;
        """
        params = (
            match.player_a_id,
            match.player_b_id,
            match.winner_id,
            match.categorie_id,
            match.match_format_id,
            match.match_date,
            match.court_id,
            match.club_id,
            match.tournament_id,
            match.location,
            match.status,
            match.stat_profile_id,
            match.sets_to_win,
            match.games_to_win_set,
            match.games_difference_to_win_set,
            match.tie_break_enabled,
            match.tie_break_trigger_games,
            match.tie_break_points,
            match.tie_break_difference,
            match.no_ad,
            match.no_let,
            match.super_tie_break_last_set,
            match.super_tie_break_points,
            match.super_tie_break_difference,
            match.scheduled_start_time,
            match.actual_start_time,
            match.actual_end_time,
            match.created_by_user_id,
            match.notes,
            match.created_at,
        )
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                new_id = cur.fetchone()[0]
            conn.commit()

        match.id = new_id
        return new_id

    def get_by_id(self, match_id: int) -> Optional[Match]:
        sql = """
            SELECT
                id, player_a_id, player_b_id, winner_id, categorie_id, match_format_id,
                match_date, court_id, club_id, tournament_id, location, status,
                stat_profile_id,
                sets_to_win, games_to_win_set, games_difference_to_win_set,
                tie_break_enabled, tie_break_trigger_games, tie_break_points,
                tie_break_difference, no_ad, no_let,
                super_tie_break_last_set, super_tie_break_points,
                super_tie_break_difference,
                scheduled_start_time, actual_start_time, actual_end_time,
                created_by_user_id, notes, created_at
            FROM t_match
            WHERE id = %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (match_id,))
                row = cur.fetchone()

        if row is None:
            return None

        return Match(
            id=row[0],
            player_a_id=row[1],
            player_b_id=row[2],
            winner_id=row[3],
            categorie_id=row[4],
            match_format_id=row[5],
            match_date=row[6],
            court_id=row[7],
            club_id=row[8],
            tournament_id=row[9],
            location=row[10],
            status=row[11],
            stat_profile_id=row[12],
            sets_to_win=row[13],
            games_to_win_set=row[14],
            games_difference_to_win_set=row[15],
            tie_break_enabled=row[16],
            tie_break_trigger_games=row[17],
            tie_break_points=row[18],
            tie_break_difference=row[19],
            no_ad=row[20],
            no_let=row[21],
            super_tie_break_last_set=row[22],
            super_tie_break_points=row[23],
            super_tie_break_difference=row[24],
            scheduled_start_time=row[25],
            actual_start_time=row[26],
            actual_end_time=row[27],
            created_by_user_id=row[28],
            notes=row[29],
            created_at=row[30],
        )

    def terminer(
        self,
        match_id: int,
        winner_id: Optional[int],
        status: str = "termine",
        actual_end_time=None,
    ) -> None:
        sql = """
            UPDATE t_match
            SET winner_id = %s,
                status = %s,
                actual_end_time = COALESCE(%s, NOW())
            WHERE id = %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (winner_id, status, actual_end_time, match_id))
            conn.commit()

    def lister_tous(self) -> list[dict]:
        sql = """
            SELECT id, player_a_id, player_b_id, winner_id, match_date, status
            FROM t_match
            ORDER BY id DESC;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()
        return [
            {"id": r[0], "player_a_id": r[1], "player_b_id": r[2],
             "winner_id": r[3], "match_date": r[4], "status": r[5]}
            for r in rows
        ]