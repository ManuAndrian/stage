from typing import Callable, List, Optional
import psycopg

from Entity.Club import Club
from Entity.Repository.Club_Repository import ClubRepository


def _build_repo(connection_factory: Callable[[], psycopg.Connection]) -> ClubRepository:
    return ClubRepository(connection_factory)



def get_club(
    club_id: int,
    connection_factory: Callable[[], psycopg.Connection],
) -> Optional[Club]:
    return _build_repo(connection_factory).get_by_id(club_id)


def lister_clubs(
    connection_factory: Callable[[], psycopg.Connection],
) -> List[Club]:
    return _build_repo(connection_factory).lister_tous()


def creer_club(
    connection_factory,
    *,
    name: Optional[str] = None,
    acronym: Optional[str] = None,
    city: Optional[str] = None,
    court_count: Optional[int] = None,
    section_id: Optional[int] = None,
) -> Club:
    club = Club(name=name, acronym=acronym, city=city,
                court_count=court_count, section_id=section_id)
    club.id = _build_repo(connection_factory).inserer(club)
    return club


def modifier_club(
    club_id: int,
    connection_factory,
    *,
    name: Optional[str] = None,
    acronym: Optional[str] = None,
    city: Optional[str] = None,
    court_count: Optional[int] = None,
    section_id: Optional[int] = None,
) -> Optional[Club]:
    repo = _build_repo(connection_factory)
    existant = repo.get_by_id(club_id)
    if existant is None:
        return None

    if name is not None: existant.name = name
    if acronym is not None: existant.acronym = acronym
    if city is not None: existant.city = city
    if court_count is not None: existant.court_count = court_count
    if section_id is not None: existant.section_id = section_id

    existant.__post_init__()

    sql = """
        UPDATE t_club
        SET name = %s, acronym = %s, city = %s, court_count = %s, section_id = %s
        WHERE id = %s;
    """
    with connection_factory() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (existant.name, existant.acronym, existant.city,
                              existant.court_count, existant.section_id, club_id))
        conn.commit()
    return repo.get_by_id(club_id)

    
def supprimer_club(
    club_id: int,
    connection_factory: Callable[[], psycopg.Connection],
) -> bool:
    sql = "DELETE FROM t_club WHERE id = %s;"
    with connection_factory() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (club_id,))
            deleted = cur.rowcount > 0
        conn.commit()
    return deleted