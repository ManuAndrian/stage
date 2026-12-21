from typing import Callable, List, Optional
import psycopg
from Entity.Categorie import Categorie

COLONNES = "id, code, label, gender"


class CategorieRepository:
    def __init__(self, connection_factory: Callable[[], psycopg.Connection]):
        self._connexion = connection_factory

    @staticmethod
    def _depuis_ligne(l) -> Categorie:
        return Categorie(id=l[0], code=l[1], label=l[2], gender=l[3])

    def inserer(self, c: Categorie) -> int:
        sql = "INSERT INTO t_categorie (code, label, gender) VALUES (%s, %s, %s) RETURNING id;"
        with self._connexion() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (c.code, c.label, c.gender))
                new_id = cur.fetchone()[0]
            conn.commit()
        return new_id

    def get_by_id(self, categorie_id: int) -> Optional[Categorie]:
        with self._connexion() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT {COLONNES} FROM t_categorie WHERE id = %s;", (categorie_id,))
                l = cur.fetchone()
        return self._depuis_ligne(l) if l else None

    def lister_tous(self) -> List[Categorie]:
        with self._connexion() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT {COLONNES} FROM t_categorie ORDER BY id;")
                lignes = cur.fetchall()
        return [self._depuis_ligne(l) for l in lignes]