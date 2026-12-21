from typing import Callable, List, Optional
import psycopg

from Entity.Section import Section


class SectionRepository:
    def __init__(self, connection_factory: Callable[[], psycopg.Connection]) -> None:
        self.connection_factory = connection_factory

    def inserer(self, section: Section) -> int:
        sql = """
            INSERT INTO t_sections (name, acronym, league_id, notes)
            VALUES (%s, %s, %s, %s)
            RETURNING id, created_at;
        """
        with self.connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (section.name, section.acronym, section.league_id, section.notes),
                )
                row = cur.fetchone()
            conn.commit()

        section.id = row[0]
        section.created_at = row[1]
        return section.id

    def get_by_id(self, section_id: int) -> Optional[Section]:
        sql = """
            SELECT id, name, acronym, league_id, notes, created_at
            FROM t_sections
            WHERE id = %s;
        """
        with self.connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (section_id,))
                row = cur.fetchone()

        if row is None:
            return None

        return Section(
            id=row[0],
            name=row[1],
            acronym=row[2],
            league_id=row[3],
            notes=row[4],
            created_at=row[5],
        )

    def lister_tous(self) -> List[Section]:
        sql = """
            SELECT id, name, acronym, league_id, notes, created_at
            FROM t_sections
            ORDER BY id ASC;
        """
        with self.connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()

        return [
            Section(
                id=r[0],
                name=r[1],
                acronym=r[2],
                league_id=r[3],
                notes=r[4],
                created_at=r[5],
            )
            for r in rows
        ]

    def lister_par_league(self, league_id: int) -> List[Section]:
        sql = """
            SELECT id, name, acronym, league_id, notes, created_at
            FROM t_sections
            WHERE league_id = %s
            ORDER BY id ASC;
        """
        with self.connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (league_id,))
                rows = cur.fetchall()

        return [
            Section(
                id=r[0],
                name=r[1],
                acronym=r[2],
                league_id=r[3],
                notes=r[4],
                created_at=r[5],
            )
            for r in rows
        ]

    def mettre_a_jour(self, section: Section) -> Optional[Section]:
        if section.id is None:
            return None
        sql = """
            UPDATE t_sections
            SET name = %s, acronym = %s, league_id = %s, notes = %s
            WHERE id = %s
            RETURNING id, name, acronym, league_id, notes, created_at;
        """
        with self.connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        section.name,
                        section.acronym,
                        section.league_id,
                        section.notes,
                        section.id,
                    ),
                )
                row = cur.fetchone()
            conn.commit()

        if row is None:
            return None

        return Section(
            id=row[0],
            name=row[1],
            acronym=row[2],
            league_id=row[3],
            notes=row[4],
            created_at=row[5],
        )

    def supprimer(self, section_id: int) -> bool:
        sql = "DELETE FROM t_sections WHERE id = %s;"
        with self.connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (section_id,))
                deleted = cur.rowcount > 0
            conn.commit()
        return deleted