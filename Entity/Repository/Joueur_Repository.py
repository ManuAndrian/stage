from typing import Callable, List, Optional

import psycopg

from Entity.Joueur import Joueur

class JoueurRepository:
    """Accès aux données PostgreSQL pour la table t_joueur."""

    def __init__(self, connection_factory: Callable[[], psycopg.Connection]) -> None:
        self._get_conn = connection_factory

    def inserer(self, joueur: Joueur) -> int:
        sql = """
            INSERT INTO t_joueur (
                first_name, last_name, gender, birth_date, phone, email,
                address, nationality, categorie_id, club_id,
                father, father_phone, father_email,
                mother, mother_phone, mother_email,
                photo, notes, created_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s
            )
            RETURNING id;
        """
        params = (
            joueur.first_name,
            joueur.last_name,
            joueur.gender,
            joueur.birth_date,
            joueur.phone,
            joueur.email,
            joueur.address,
            joueur.nationality,
            joueur.categorie_id,
            joueur.club_id,
            joueur.father,
            joueur.father_phone,
            joueur.father_email,
            joueur.mother,
            joueur.mother_phone,
            joueur.mother_email,
            joueur.photo,
            joueur.notes,
            joueur.created_at,
        )
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                new_id = cur.fetchone()[0]
            conn.commit()

        joueur.id = new_id
        return new_id

    def get_by_id(self, joueur_id: int) -> Optional[Joueur]:
        sql = """
            SELECT
                id, first_name, last_name, gender, birth_date, phone, email,
                address, nationality, categorie_id, club_id,
                father, father_phone, father_email,
                mother, mother_phone, mother_email,
                photo, notes, created_at
            FROM t_joueur
            WHERE id = %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (joueur_id,))
                row = cur.fetchone()

        if row is None:
            return None

        return Joueur(
            id=row[0],
            first_name=row[1],
            last_name=row[2],
            gender=row[3],
            birth_date=row[4],
            phone=row[5],
            email=row[6],
            address=row[7],
            nationality=row[8],
            categorie_id=row[9],
            club_id=row[10],
            father=row[11],
            father_phone=row[12],
            father_email=row[13],
            mother=row[14],
            mother_phone=row[15],
            mother_email=row[16],
            photo=row[17],
            notes=row[18],
            created_at=row[19],
        )

    def lister_tous(self) -> List[Joueur]:
        sql = """
            SELECT
                id, first_name, last_name, gender, birth_date, phone, email,
                address, nationality, categorie_id, club_id,
                father, father_phone, father_email,
                mother, mother_phone, mother_email,
                photo, notes, created_at
            FROM t_joueur
            ORDER BY id ASC;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()

        return [
            Joueur(
                id=r[0],
                first_name=r[1],
                last_name=r[2],
                gender=r[3],
                birth_date=r[4],
                phone=r[5],
                email=r[6],
                address=r[7],
                nationality=r[8],
                categorie_id=r[9],
                club_id=r[10],
                father=r[11],
                father_phone=r[12],
                father_email=r[13],
                mother=r[14],
                mother_phone=r[15],
                mother_email=r[16],
                photo=r[17],
                notes=r[18],
                created_at=r[19],
            )
            for r in rows
        ]