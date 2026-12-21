from typing import Callable, List, Optional
import psycopg

from Entity.Categorie import Categorie
from Entity.Repository.Categorie_Repository import CategorieRepository


def _build_repo(connection_factory: Callable[[], psycopg.Connection]) -> CategorieRepository:
    return CategorieRepository(connection_factory)


def get_categorie(
    categorie_id: int,
    connection_factory: Callable[[], psycopg.Connection],
) -> Optional[Categorie]:
    return _build_repo(connection_factory).get_by_id(categorie_id)


def lister_categories(
    connection_factory: Callable[[], psycopg.Connection],
) -> List[Categorie]:
    return _build_repo(connection_factory).lister_tous()


def creer_categorie(connection_factory, *, code=None, label=None, gender=None) -> Categorie:
    categorie = Categorie(code=code, label=label, gender=gender)
    categorie.id = _build_repo(connection_factory).inserer(categorie)
    return categorie

def modifier_categorie(categorie_id, connection_factory, *, code=None, label=None, gender=None):
    repo = _build_repo(connection_factory)
    existant = repo.get_by_id(categorie_id)
    if existant is None:
        return None
    if code is not None: existant.code = code
    if label is not None: existant.label = label
    if gender is not None: existant.gender = gender
    existant.__post_init__()
    sql = "UPDATE t_categorie SET code = %s, label = %s, gender = %s WHERE id = %s;"
    with connection_factory() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (existant.code, existant.label, existant.gender, categorie_id))
        conn.commit()
    return repo.get_by_id(categorie_id)
    if nom is not None:
        existant.nom = nom
    if code is not None:
        existant.code = code
    if description is not None:
        existant.description = description

    existant.__post_init__()

    sql = """
        UPDATE t_categorie
        SET nom = %s, code = %s, description = %s
        WHERE id = %s;
    """
    with connection_factory() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (existant.nom, existant.code, existant.description, categorie_id))
        conn.commit()

    return repo.get_by_id(categorie_id)


def supprimer_categorie(
    categorie_id: int,
    connection_factory: Callable[[], psycopg.Connection],
) -> bool:
    sql = "DELETE FROM t_categorie WHERE id = %s;"
    with connection_factory() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (categorie_id,))
            deleted = cur.rowcount > 0
        conn.commit()
    return deleted