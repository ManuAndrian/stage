from datetime import date
from typing import Callable, List, Optional
import psycopg

from Entity.Joueur import Joueur
from Entity.Repository.Joueur_Repository import JoueurRepository
from api.schema.Joueur import JoueurCreate, JoueurUpdate


def _build_repo(connection_factory: Callable[[], psycopg.Connection]) -> JoueurRepository:
    return JoueurRepository(connection_factory)


def creer_joueur(
    connection_factory: Callable[[], psycopg.Connection],
    data: Optional[JoueurCreate] = None,
    *,
    first_name: Optional[str] = None,
    last_name: Optional[str] = None,
    gender: Optional[str] = None,
    birth_date: Optional[date] = None,
    phone: Optional[str] = None,
    email: Optional[str] = None,
    address: Optional[str] = None,
    nationality: Optional[str] = None,
    categorie_id: Optional[int] = None,
    club_id: Optional[int] = None,
    father: Optional[str] = None,
    father_phone: Optional[str] = None,
    father_email: Optional[str] = None,
    mother: Optional[str] = None,
    mother_phone: Optional[str] = None,
    mother_email: Optional[str] = None,
    notes: Optional[str] = None,
) -> Joueur:
    """Crée un joueur en base et retourne l'objet Joueur avec son id."""
    payload = data.model_dump() if data is not None else {}

    overrides = {
        "first_name": first_name,
        "last_name": last_name,
        "gender": gender,
        "birth_date": birth_date,
        "phone": phone,
        "email": email,
        "address": address,
        "nationality": nationality,
        "categorie_id": categorie_id,
        "club_id": club_id,
        "father": father,
        "father_phone": father_phone,
        "father_email": father_email,
        "mother": mother,
        "mother_phone": mother_phone,
        "mother_email": mother_email,
        "notes": notes,
    }
    for key, val in overrides.items():
        if val is not None:
            payload[key] = val

    joueur = Joueur(**payload)
    repo = _build_repo(connection_factory)
    new_id = repo.inserer(joueur)
    joueur.id = new_id
    return joueur


def get_joueur(
    joueur_id: int,
    connection_factory: Callable[[], psycopg.Connection],
) -> Optional[Joueur]:
    """Récupère un joueur par son id (ou None s'il n'existe pas)."""
    repo = _build_repo(connection_factory)
    return repo.get_by_id(joueur_id)

def lister_joueurs(
    connection_factory: Callable[[], psycopg.Connection],
) -> List[Joueur]:
    """Retourne tous les joueurs triés par id."""
    repo = _build_repo(connection_factory)
    return repo.lister_tous()


def modifier_joueur(
    joueur_id: int,
    data: JoueurUpdate,
    connection_factory: Callable[[], psycopg.Connection],
) -> Optional[Joueur]:
    """Met à jour les champs fournis d'un joueur et retourne le Joueur mis à jour."""
    repo = _build_repo(connection_factory)
    existant = repo.get_by_id(joueur_id)
    if existant is None:
        return None

    updates = data.model_dump(exclude_unset=True)
    for champ, valeur in updates.items():
        if hasattr(existant, champ):
            setattr(existant, champ, valeur)

    # Ré-exécute la validation de la dataclass si présente
    if hasattr(existant, "__post_init__"):
        existant.__post_init__()

    sql = """
        UPDATE t_joueur
        SET
            first_name = %s,
            last_name = %s,
            gender = %s,
            birth_date = %s,
            phone = %s,
            email = %s,
            address = %s,
            nationality = %s,
            categorie_id = %s,
            club_id = %s,
            father = %s,
            father_phone = %s,
            father_email = %s,
            mother = %s,
            mother_phone = %s,
            mother_email = %s,
            notes = %s
        WHERE id = %s;
    """
    params = (
        existant.first_name,
        existant.last_name,
        existant.gender,
        existant.birth_date,
        existant.phone,
        existant.email,
        existant.address,
        existant.nationality,
        existant.categorie_id,
        existant.club_id,
        existant.father,
        existant.father_phone,
        existant.father_email,
        existant.mother,
        existant.mother_phone,
        existant.mother_email,
        existant.notes,
        joueur_id,
    )

    with connection_factory() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
        conn.commit()

    return repo.get_by_id(joueur_id)


def supprimer_joueur(
    joueur_id: int,
    connection_factory: Callable[[], psycopg.Connection],
) -> bool:
    """Supprime un joueur par son id. Retourne True si supprimé, False sinon."""
    sql = "DELETE FROM t_joueur WHERE id = %s;"
    with connection_factory() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (joueur_id,))
            deleted = cur.rowcount > 0
        conn.commit()
    return deleted