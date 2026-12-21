import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

import psycopg

# Permet d'exécuter ce fichier directement depuis n'importe quel dossier
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bdd.conn.db_connexion import get_connection  # noqa: E402
from Entity.Joueur import Joueur  # noqa: E402
from Entity.Match import Match  # noqa: E402
from Entity.Set import Set  # noqa: E402
from Entity.Jeu import Jeu  # noqa: E402
from Entity.HistoriquePoint import HistoriquePoint  # noqa: E402
from Entity.Repository.Joueur_Repository import JoueurRepository  # noqa: E402
from Entity.Repository.Match_Repository import MatchRepository  # noqa: E402
from Entity.Repository.Set_Repository import SetRepository  # noqa: E402
from Entity.Repository.Jeux_Repository import JeuRepository  # noqa: E402
from Entity.Repository.HistoriqueRepository import HistoriquePointRepository  # noqa: E402

class TennisService:
    """Orchestre la logique métier et la persistance d'un match de tennis."""

    def __init__(
        self,
        connection_factory: Callable[[], psycopg.Connection] = get_connection,
    ) -> None:
        self.joueurs = JoueurRepository(connection_factory)
        self.matchs = MatchRepository(connection_factory)
        self.sets = SetRepository(connection_factory)
        self.jeux = JeuRepository(connection_factory)
        self.historique = HistoriquePointRepository(connection_factory)

    def creer_joueur(self, joueur: Joueur) -> Joueur:
        self.joueurs.inserer(joueur)
        return joueur

    def demarrer_match(
        self,
        player_a_id: int,
        player_b_id: int,
        match_date: Optional[date] = None,
        sets_to_win: int = 2,
        games_to_win_set: int = 6,
        tie_break_enabled: bool = True,
        no_ad: bool = False,
        location: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Match:
        now = datetime.now(timezone.utc)
        match = Match(
            player_a_id=player_a_id,
            player_b_id=player_b_id,
            match_date=match_date or date.today(),
            location=location,
            status="en_cours",
            sets_to_win=sets_to_win,
            games_to_win_set=games_to_win_set,
            tie_break_enabled=tie_break_enabled,
            no_ad=no_ad,
            actual_start_time=now,
            notes=notes,
        )
        self.matchs.inserer(match)
        return match

    def ouvrir_set(self, match_id: int, set_number: int, notes: Optional[str] = None) -> Set:
        s = Set(
            match_id=match_id,
            set_number=set_number,
            player_a_games=0,
            player_b_games=0,
            notes=notes,
        )
        self.sets.inserer(s)
        return s

    def ouvrir_jeu(
        self,
        set_id: int,
        game_number: int,
        server_id: Optional[int] = None,
        is_tie_break: bool = False,
        notes: Optional[str] = None,
    ) -> Jeu:
        jeu = Jeu(
            set_id=set_id,
            game_number=game_number,
            server_id=server_id,
            player_a_points=0,
            player_b_points=0,
            is_tie_break=is_tie_break,
            notes=notes,
        )
        self.jeux.inserer(jeu)
        return jeu

    def enregistrer_points_jeu(self, jeu_id: int, player_a_points: int, player_b_points: int) -> None:
        self.jeux.mettre_a_jour_points(jeu_id, player_a_points, player_b_points)

    def enregistrer_score_set(self, set_id: int, player_a_games: int, player_b_games: int) -> None:
        self.sets.mettre_a_jour_jeux(set_id, player_a_games, player_b_games)

    def enregistrer_point(
        self,
        jeu_id: int,
        point_number: int,
        score_a: str,
        score_b: str,
        reason: str,
        winner_id: Optional[int] = None,
        frame_index: Optional[int] = None,
    ) -> HistoriquePoint:
        point = HistoriquePoint(
            jeu_id=jeu_id,
            point_number=point_number,
            winner_id=winner_id,
            score_a=score_a,
            score_b=score_b,
            reason=reason,
            frame_index=frame_index,
        )
        self.historique.inserer(point)
        return point

    def lister_points_jeu(self, jeu_id: int) -> List[HistoriquePoint]:
        return self.historique.lister_par_jeu(jeu_id)

    def terminer_jeu(
        self,
        jeu_id: int,
        winner_id: Optional[int],
        final_score_a: Optional[str] = None,
        final_score_b: Optional[str] = None,
    ) -> None:
        self.jeux.terminer(
            jeu_id=jeu_id,
            winner_id=winner_id,
            final_score_a=final_score_a,
            final_score_b=final_score_b,
            ended_at=datetime.now(timezone.utc),
        )

    def terminer_match(self, match_id: int, winner_id: Optional[int], status: str = "termine") -> None:
        self.matchs.terminer(
            match_id=match_id,
            winner_id=winner_id,
            status=status,
            actual_end_time=datetime.now(timezone.utc),
        )