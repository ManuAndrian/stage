from typing import Callable, List, Optional
import psycopg

from api.schemas.section import SectionCreate, SectionUpdate
from Entity.Repository.Section_Repository import SectionRepository
from Entity.Section import Section


def _build_repo(connection_factory: Callable[[], psycopg.Connection]) -> SectionRepository:
    return SectionRepository(connection_factory)


def creer_section(
    connection_factory: Callable[[], psycopg.Connection],
    data: SectionCreate,
) -> Section:
    section = Section(
        name=data.name,
        acronym=data.acronym,
        league_id=data.league_id,
        notes=data.notes,
    )
    repo = _build_repo(connection_factory)
    repo.inserer(section)
    return section


def get_section(
    section_id: int,
    connection_factory: Callable[[], psycopg.Connection],
) -> Optional[Section]:
    return _build_repo(connection_factory).get_by_id(section_id)


def lister_sections(
    connection_factory: Callable[[], psycopg.Connection],
    league_id: Optional[int] = None,
) -> List[Section]:
    repo = _build_repo(connection_factory)
    if league_id is not None:
        return repo.lister_par_league(league_id)
    return repo.lister_tous()


def modifier_section(
    section_id: int,
    data: SectionUpdate,
    connection_factory: Callable[[], psycopg.Connection],
) -> Optional[Section]:
    repo = _build_repo(connection_factory)
    existant = repo.get_by_id(section_id)
    if existant is None:
        return None

    updates = data.model_dump(exclude_unset=True)
    for champ, valeur in updates.items():
        if hasattr(existant, champ):
            setattr(existant, champ, valeur)

    existant.__post_init__()
    return repo.mettre_a_jour(existant)


def supprimer_section(
    section_id: int,
    connection_factory: Callable[[], psycopg.Connection],
) -> bool:
    return _build_repo(connection_factory).supprimer(section_id)