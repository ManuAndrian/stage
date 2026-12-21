"""test_vers_base.py — test de bout en bout : CSVs -> classes -> score -> (option) base.

Rejoue la même pipeline que annoter_echanges.py (balle -> rebonds -> separer ->
fusion services), puis extrait le score via extraction_score.extraire_score et
l'affiche. Avec --vers-base, crée (ou réutilise) les deux joueurs en base et
insère le match via score_vers_base.alimenter_base_score.

Prérequis :
  - *_ball.csv     : sortie de run_video.py (ou ball_clean.py)
  - *_joueurs.csv  : sortie de detect_joueur.py
  - identite.json  : sortie de id_joueur.py (--identite ; optionnel sans changement de camp)
  - court.json     : coins du court

Usage (PowerShell, depuis WASB-SBDT) :
  # 1) test sans base : affiche le score extrait
  python analyse/test_vers_base.py --csv test_lo/mp3_ball.csv ^
      --players-csv test_lo/mp3_joueurs.csv --court court.json ^
      --identite identite_mp3.json --fps 30

  # 2) insertion en base : crée les joueurs puis insère le match
  python analyse/test_vers_base.py --csv test_lo/mp3_ball.csv ^
      --players-csv test_lo/mp3_joueurs.csv --court court.json ^
      --identite identite_mp3.json --fps 30 --vers-base ^
      --nom-a "Rakotomalala Jean" --nom-b "Rabe Andry"
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
ANALYSE = Path(__file__).resolve().parent
for _p in (str(RACINE), str(ANALYSE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chemins  # noqa: F401  (ajoute models/ et la racine à sys.path)

from separation import (Balle, charger_court, filtrer_balles,
                        charger_homographie_court, separer,
                        resolution_auto, Court, MARGE_M)
from fusion import analyser_avec_services
from extraction_score import extraire_score, afficher_donnees, verifier_coherence
from id_joueur import IdentiteJoueurs


def construire_classes(args):
    """Pipeline amont : ball.csv + joueurs.csv -> classes fusionnées + services."""
    df_raw = pd.read_csv(args.csv)
    df_raw = filtrer_balles(df_raw, H_px2m=charger_homographie_court(args.court),
                            v_max_px=140.0, max_trou_interp=15)
    vis = df_raw[(df_raw["visible"] == 1) & df_raw["x"].notna() & df_raw["y"].notna()]
    if "source" in vis.columns:
        vis = vis[vis["source"].astype(str) != "interp"]
    balle = Balle(vis["frame"].astype(int).tolist(),
                  vis["x"].astype(float).tolist(),
                  vis["y"].astype(float).tolist(), fps=args.fps)
    evts = balle.detecter_rebonds(cache=args.cache, min_z=4,
                                  continuite_x=False, ecart_min=3)
    court = charger_court(args.court) if args.court else None
    larg, haut = resolution_auto(args.csv, args.court)
    df_joueurs = pd.read_csv(args.players_csv) if args.players_csv else None
    rapport_joueurs = []
    classes, alertes, doubles = separer(
        evts, args.fps, args.y_split, court, not args.double, args.marge,
        balle=balle, largeur_px=larg, hauteur_px=haut,
        df_joueurs=df_joueurs, rapport_joueurs=rapport_joueurs)
    for f, msg, detail in rapport_joueurs:
        print(f"  validation img {f:7.1f} : {msg} — {detail}")
    court_srv = Court.load(args.court) if args.court else None
    classes, alertes, doubles, services = analyser_avec_services(
        classes, alertes, doubles, df_raw,
        fps=args.fps, hauteur_px=haut, df_joueurs=df_joueurs, court=court_srv)
    return classes, services, df_joueurs


def charger_identite(args):
    if not args.identite:
        return None
    if args.identite.suffix == ".json":
        return IdentiteJoueurs.charger(str(args.identite))
    return IdentiteJoueurs.depuis_video(args.video, pd.read_csv(args.players_csv),
                                        args.proche_initial, args.fps)


def main():
    ap = argparse.ArgumentParser(description="Test de bout en bout vers la base")
    ap.add_argument("--csv", "--ball-csv", dest="csv", required=True, type=Path)
    ap.add_argument("--players-csv", type=Path, default=None)
    ap.add_argument("--court", type=Path, default=Path("court.json"))
    ap.add_argument("--video", type=Path, default=None,
                    help="vidéo (requis seulement si --identite est un dossier, pas un .json)")
    ap.add_argument("--identite", type=Path, default=None,
                    help="identite_*.json (id_joueur.py) ; sans lui, mapping côté = position")
    ap.add_argument("--proche-initial", default="A", choices=["A", "B"])
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--cache", type=int, default=10)
    ap.add_argument("--y-split", type=float, default=520.0)
    ap.add_argument("--marge", type=float, default=MARGE_M)
    ap.add_argument("--double", action="store_true")
    ap.add_argument("--joueur-proche-defaut", default="A", choices=["A", "B"],
                    help="personne côté proche si pas d'identite ni serveur detecte")
    # ---- insertion en base ----
    ap.add_argument("--vers-base", action="store_true",
                    help="insère le match dans PostgreSQL")
    ap.add_argument("--id-a", type=int, default=None, help="id t_joueur de la personne A")
    ap.add_argument("--id-b", type=int, default=None, help="id t_joueur de la personne B")
    ap.add_argument("--nom-a", default=None, help="crée le joueur A : 'Prenom Nom'")
    ap.add_argument("--nom-b", default=None, help="crée le joueur B : 'Prenom Nom'")
    args = ap.parse_args()

    classes, services, df_joueurs = construire_classes(args)
    print(f"{len(classes)} événements, {len(services)} service(s) détecté(s).")

    identite = charger_identite(args)
    if identite is not None and identite.avertissements:
        for w in identite.avertissements:
            print("ATTENTION identité :", w)

    donnees = extraire_score(
        classes=classes,
        services=services,
        fps=args.fps,
        id_a=args.id_a if args.id_a is not None else "A",
        id_b=args.id_b if args.id_b is not None else "B",
        joueur_proche_defaut=args.joueur_proche_defaut,
        identite=identite,
    )
    afficher_donnees(donnees)
    pb = verifier_coherence(donnees)
    print("\nCohérence :", "OK" if not pb else "PROBLÈMES")
    for x in pb:
        print("  -", x)

    if not args.vers_base:
        return

    # ---- insertion en base ----
    from score_vers_base import alimenter_base_score
    from Entity.Service import TennisService
    from Entity import Joueur

    service = TennisService()
    id_a, id_b = args.id_a, args.id_b
    if id_a is None and args.nom_a:
        prenom, _, nom = args.nom_a.partition(" ")
        j = Joueur(first_name=prenom, last_name=nom or None)
        id_a = service.creer_joueur(j).id
    if id_b is None and args.nom_b:
        prenom, _, nom = args.nom_b.partition(" ")
        j = Joueur(first_name=prenom, last_name=nom or None)
        id_b = service.creer_joueur(j).id
    if id_a is None or id_b is None:
        sys.exit("Il faut --id-a/--id-b ou --nom-a/--nom-b pour identifier les joueurs en base.")

    match_id = alimenter_base_score(
        classes=classes,
        fps=args.fps,
        player_a_id=id_a,
        player_b_id=id_b,
        identite=identite,
        services=services,
    )
    print(f"\nMatch inséré : t_match.id = {match_id}")


if __name__ == "__main__":
    main()
