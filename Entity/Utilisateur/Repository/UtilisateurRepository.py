from typing import Callable, Optional

import psycopg

from Entity.Utilisateur.Utilisateur import Utilisateur


class UtilisateurRepository:
    """Accès aux tables t_utilisateur / t_utilisateur_roles / t_roles."""

    def __init__(self, connection_factory: Callable[[], psycopg.Connection]) -> None:
        self._get_conn = connection_factory

    def get_par_email(self, email: str) -> Optional[Utilisateur]:
        sql = """
            SELECT u.id, u.first_name, u.last_name, u.phone, u.email,
                   u.password_hash, u.active, u.created_at,
                   COALESCE(array_agg(r.code) FILTER (WHERE r.code IS NOT NULL), '{}')
            FROM t_utilisateur u
            LEFT JOIN t_utilisateur_roles ur ON ur.user_id = u.id
            LEFT JOIN t_roles r ON r.id = ur.role_id
            WHERE lower(u.email) = lower(%s)
            GROUP BY u.id;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (email,))
                row = cur.fetchone()

        if row is None:
            return None

        return Utilisateur(
            id=row[0],
            first_name=row[1],
            last_name=row[2],
            phone=row[3],
            email=row[4],
            password_hash=row[5],
            active=row[6],
            created_at=row[7],
            roles=list(row[8]) if row[8] else [],
        )
