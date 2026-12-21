import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

_ANALYSE = str(Path(__file__).resolve().parent.parent)
if _ANALYSE not in sys.path:
    sys.path.insert(0, _ANALYSE)

import chemins  # noqa: F401  (ajoute la racine WASB-SBDT à sys.path)

from Entity.Service.Tennis_service import TennisService
from extraction_score import extraire_score, ReglesMatch

_STATUT_VERS_BASE = {"completed": "termine", "in_progress": "en_cours"}


def alimenter_base_score(
    classes: List[Dict[str, Any]],
    fps: float,
    player_a_id: int,
    player_b_id: int,
    match_date: Optional[date] = None,
    notes: Optional[str] = None,
    services: Optional[List[Dict[str, Any]]] = None,
    identite=None,
    regles: Optional[ReglesMatch] = None,
    serveur_initial: Optional[str] = None,
    joueur_proche_defaut: str = "A",
) -> int:
    """
    Extrait les données de score et l'historique des points depuis `classes`,
    puis les persiste dans PostgreSQL via `TennisService`.

    `classes` : sortie fusionnée de separation.separer + service.py
                (événements de jeu ET services, avec source/numero_service).
    `identite` : IdentiteJoueurs ou chemin vers identite_*.json (id_joueur.py).
                Convention : la personne "A" de l'identité = player_a_id,
                "B" = player_b_id (celle qui était côté proche à la calibration
                si --proche-initial A).
    `services` : liste des services détectés ; si None, extraite de `classes`.

    Retourne l'identifiant du match créé (`t_match.id`).
    """
    
    if isinstance(identite, str):
        from id_joueur import IdentiteJoueurs
        identite = IdentiteJoueurs.charger(identite)

    service = TennisService()

    donnees = extraire_score(
        classes=classes,
        services=services,
        fps=fps,
        regles=regles,
        serveur_initial=serveur_initial,
        id_a=player_a_id,
        id_b=player_b_id,
        joueur_proche_defaut=joueur_proche_defaut,
        identite=identite,
    )

    if donnees.alertes:
        print(f"{len(donnees.alertes)} alerte(s) pendant l'extraction :")
        for a in donnees.alertes:
            print("  -", a)
    print(f"{len(donnees.points_indetermines)} point(s) indéterminé(s) (non insérés).")

    match = service.demarrer_match(
        player_a_id=player_a_id,
        player_b_id=player_b_id,
        match_date=match_date or date.today(),
        notes=notes,
    )

    # 1. Création et mise à jour des sets
    sets_par_num = {}
    for s_ext in donnees.sets:
        s_obj = service.ouvrir_set(
            match_id=match.id,
            set_number=s_ext["set_number"],
        )
        service.enregistrer_score_set(
            set_id=s_obj.id,
            player_a_games=s_ext["player_a_games"],
            player_b_games=s_ext["player_b_games"],
        )
        sets_par_num[s_ext["set_number"]] = s_obj

    # 2. Création des jeux, mise à jour des compteurs et clôture si le jeu est terminé
    jeux_par_cle = {}

    for j_ext in donnees.jeux:
        s_obj = sets_par_num.get(j_ext["set_number"])
        if s_obj is None:
            continue

        j_obj = service.ouvrir_jeu(
            set_id=s_obj.id,
            game_number=j_ext["game_number"],
            server_id=j_ext["server_id"],
            is_tie_break=j_ext["is_tie_break"],
        )
        service.enregistrer_points_jeu(
            jeu_id=j_obj.id,
            player_a_points=j_ext["player_a_points"],
            player_b_points=j_ext["player_b_points"],
        )

        # Clôture seulement si le jeu est réellement terminé (winner_id renseigné) :
        # le jeu en cours a des scores d'affichage mais ne doit pas être clôturé.
        if j_ext["winner_id"] is not None:
            service.terminer_jeu(
                jeu_id=j_obj.id,
                winner_id=j_ext["winner_id"],
                final_score_a=j_ext["final_score_a"],
                final_score_b=j_ext["final_score_b"],
            )

        jeux_par_cle[(j_ext["set_number"], j_ext["game_number"])] = j_obj

    # 3. Insertion de l'historique point par point
    for p_ext in donnees.points:
        j_obj = jeux_par_cle.get((p_ext["set_number"], p_ext["game_number"]))
        if j_obj is None:
            continue

        service.enregistrer_point(
            jeu_id=j_obj.id,
            point_number=p_ext["point_number"],
            score_a=p_ext["score_a"],
            score_b=p_ext["score_b"],
            reason=p_ext["reason"],
            winner_id=p_ext["winner_id"],
            frame_index=p_ext["frame_index"],
        )

    # 4. Clôture du match si un gagnant est déterminé
    if donnees.winner_id is not None:
        service.terminer_match(
            match_id=match.id,
            winner_id=donnees.winner_id,
            status=_STATUT_VERS_BASE.get(donnees.status, "termine"),
        )

    return match.id
