from typing import Callable, List, Optional
import psycopg
from Entity.Club import Club

COLONNES = "id, name, acronym, city, court_count"


class ClubRepository:
    def __init__(self, connection_factory: Callable[[], psycopg.Connection]):
        self._connexion = connection_factory



    @staticmethod
    def _depuis_ligne(l) -> Club:
        return Club(id=l[0], name=l[1], acronym=l[2], city=l[3], court_count=l[4])

    def inserer(self, club: Club) -> int:
        sql = """
            INSERT INTO t_club (name, acronym, city, court_count)
            VALUES (%s, %s, %s, %s)
            RETURNING id;
        """
        with self._connexion() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (club.name, club.acronym, club.city, club.court_count))
                new_id = cur.fetchone()[0]
            conn.commit()
        return new_id

    def get_by_id(self, club_id: int) -> Optional[Club]:
        with self._connexion() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT {COLONNES} FROM t_club WHERE id = %s;", (club_id,))
                l = cur.fetchone()
        return self._depuis_ligne(l) if l else None

    def lister_tous(self) -> List[Club]:
        with self._connexion() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT {COLONNES} FROM t_club ORDER BY name;")
                lignes = cur.fetchall()
        return [self._depuis_ligne(l) for l in lignes]