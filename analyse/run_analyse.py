"""run_analyse.py — orchestrateur : vidéo -> ball.csv -> joueurs.csv -> identite.json -> score -> BDD.

Une seule commande, un seul dossier de sortie (test par défaut) :

  .venv\\Scripts\\python.exe analyse\\run_analyse.py --video video_test\\mp3.mp4 --repo .

Sorties dans test/ (une par vidéo, nommées par le nom de la vidéo) :
  <nom>_ball.csv      étape 1 : run_video_thr05.py
  <nom>_joueurs.csv   étape 2 : detect_joueur.py (+ <nom>_annote.mp4)
  identite_<nom>.json étape 3 : id_joueur.py
  court_<nom>.json    PRÉREQUIS : homographie propre à la vidéo
                      (python models\\court.py video.mp4 puis renommer le
                      court.json produit en test\\court_<nom>.json,
                      ou passer --court chemin\\vers\\court.json)
  étape 4 : separation + services + extraction_score -> affichage du score
     (+ insertion PostgreSQL avec --vers-base)

Convention : la personne "A" de l'identite_<nom>.json = player_a_id en base.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import traceback
from pathlib import Path

ANALYSE = Path(__file__).resolve().parent
RACINE = ANALYSE.parent
for _p in (str(ANALYSE),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chemins  # noqa: F401  (ajoute la racine, models/ et les sous-dossiers à sys.path)

import pandas as pd

from separation import (Balle, charger_court, filtrer_balles,
                        charger_homographie_court, separer,
                        resolution_auto, Court, MARGE_M)
from fusion import analyser_avec_services
from extraction_score import extraire_score, afficher_donnees, verifier_coherence
from id_joueur import IdentiteJoueurs

SCRIPT_BALLE = RACINE / "run_video_thr05.py"
SCRIPT_COURT = RACINE / "models" / "court.py"

# ---------------------------------------------------------------- étape 0 : court.json
def creer_court_video(video_path: Path, court_path: Path, frame: int = 0) -> Path:
    """Lance models/court.py : l'utilisateur clique les 4 coins à l'écran,
    Q valide. Le court.json produit à la racine est rangé dans court_path
    (ex. test/court_<video>.json) et verification_court.jpg à côté."""
    cmd = [sys.executable, str(SCRIPT_COURT), str(video_path.resolve())]
    if frame:
        cmd.append(str(frame))
    print(f"[RUN ] 0. Création de {court_path}")
    print("       -> cliquez les 4 coins dans l'ordre (1 lointain G, 2 lointain D,"
          " 3 proche D, 4 proche G), puis touche Q")
    subprocess.run(cmd, check=True, cwd=str(RACINE))

    genere = RACINE / "court.json"
    if not genere.exists():
        raise FileNotFoundError(
            "court.py n'a pas produit court.json (4 coins + Q requis, ou fenêtre fermée)")
    court_path.parent.mkdir(parents=True, exist_ok=True)
    genere.replace(court_path)

    verif = RACINE / "verification_court.jpg"
    if verif.exists():
        verif.replace(court_path.parent / f"verification_court_{video_path.stem}.jpg")
    print(f"[OK ] court.json -> {court_path}")
    return court_path


# ---------------------------------------------------------------- étape 1 : balle
def etape_1_run_ball(
    video_path: Path,
    sortie_dir: Path,
    csv_attendu: Path,
    repo_wasb: str,
    weights_wasb: str | None,
    device: str = "cpu",
    score_threshold: float = 0.5,
    max_disp: float = 300.0,
    roi: str | None = None,
    court: str | None = None,
    force: bool = False,
) -> Path:
    """Détection WASB de la balle -> <sortie_dir>/<nom>_ball.csv (via run_video_thr05.py)."""
    if csv_attendu.exists() and not force:
        print(f"[SKIP] Ball CSV déjà présent : {csv_attendu}")
        return csv_attendu

    sortie_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RUN ] 1. Détection balle -> {csv_attendu}")

    cmd = [
        sys.executable, str(SCRIPT_BALLE),
        "--repo", str(Path(repo_wasb).resolve()),
        "--video", str(video_path.resolve()),
        "--out", str(sortie_dir.resolve()),
        "--device", device,
        "--score-threshold", str(score_threshold),
        "--max-disp", str(max_disp),
    ]
    if weights_wasb:
        cmd += ["--weights", str(Path(weights_wasb).resolve())]
    if roi:
        cmd += ["--roi", roi]
    if court:
        cmd += ["--court", str(court)]

    subprocess.run(cmd, check=True)
    if not csv_attendu.exists():
        raise FileNotFoundError(f"Ball CSV non produit : {csv_attendu}")
    return csv_attendu


# ---------------------------------------------------------------- étape 2 : joueurs
def etape_2_detect_joueur(
    video_path: Path,
    ball_csv: Path,
    joueurs_csv: Path,
    annote_video: Path,
    court: str,
    force: bool = False,
) -> Path:
    """Tracking YOLO A/B -> <sortie_dir>/<nom>_joueurs.csv + vidéo annotée."""
    if joueurs_csv.exists() and not force:
        print(f"[SKIP] joueurs.csv déjà présent : {joueurs_csv}")
        return joueurs_csv

    if not ball_csv.exists():
        raise FileNotFoundError(f"Ball CSV introuvable : {ball_csv}")
    if not Path(court).exists():
        raise FileNotFoundError(f"court.json introuvable : {court} (étape 0a de script_v1.md)")

    joueurs_csv.parent.mkdir(parents=True, exist_ok=True)
    print(f"[RUN ] 2. Détection joueurs -> {joueurs_csv}")

    from detect_joueur import main as detect_joueur_main
    detect_joueur_main(str(video_path), str(joueurs_csv), str(annote_video), str(court))
    return joueurs_csv


# ---------------------------------------------------------------- étape 3 : identité
def etape_3_identite_joueurs(
    video_path: Path,
    joueurs_csv: Path,
    identite_json: Path,
    proche_initial: str = "A",
    fps: float = 30.0,
    force: bool = False,
) -> Path:
    """Identité par tenue (changements de camp) -> identite_<nom>.json."""
    if identite_json.exists() and not force:
        print(f"[SKIP] identité déjà présente : {identite_json}")
        return identite_json

    if not joueurs_csv.exists():
        raise FileNotFoundError(f"joueurs.csv introuvable : {joueurs_csv}")

    identite_json.parent.mkdir(parents=True, exist_ok=True)
    print(f"[RUN ] 3. Identité joueurs -> {identite_json}")

    df_joueurs = pd.read_csv(joueurs_csv)
    identite = IdentiteJoueurs.depuis_video(
        video=str(video_path),
        df_joueurs=df_joueurs,
        proche_initial=proche_initial,
        fps=fps,
    )
    for w in identite.avertissements:
        print("ATTENTION identité :", w)
    identite.sauver(str(identite_json))
    return identite_json


# ---------------------------------------------------------------- étape 4 : score -> BDD
def etape_4_score(
    ball_csv: Path,
    joueurs_csv: Path,
    identite_json: Path,
    court: str,
    fps: float = 30.0,
    cache: int = 10,
    y_split: float = 520.0,
    marge: float = MARGE_M,
    double: bool = False,
    joueur_proche_defaut: str = "A",
    # base
    vers_base: bool = False,
    id_a: int | None = None,
    id_b: int | None = None,
    nom_a: str | None = None,
    nom_b: str | None = None,
) -> None:
    """Pipeline amont (separation + services) -> extraction_score -> affichage -> BDD."""
    for p in (ball_csv, joueurs_csv, identite_json):
        if not p.exists():
            raise FileNotFoundError(f"Fichier requis manquant : {p}")

    print(f"[RUN ] 4. Score depuis {ball_csv.name}")

    df_raw = pd.read_csv(ball_csv)
    df_raw = filtrer_balles(df_raw, H_px2m=charger_homographie_court(court),
                            v_max_px=140.0, max_trou_interp=15)
    vis = df_raw[(df_raw["visible"] == 1) & df_raw["x"].notna() & df_raw["y"].notna()]
    if "source" in vis.columns:
        vis = vis[vis["source"].astype(str) != "interp"]
    balle = Balle(vis["frame"].astype(int).tolist(),
                  vis["x"].astype(float).tolist(),
                  vis["y"].astype(float).tolist(), fps=fps)
    evts = balle.detecter_rebonds(cache=cache, min_z=4,
                                  continuite_x=False, ecart_min=3)
    court_obj = charger_court(court) if court else None
    larg, haut = resolution_auto(ball_csv, court)
    df_joueurs = pd.read_csv(joueurs_csv)
    classes, alertes, doubles = separer(
        evts, fps, y_split, court_obj, not double, marge,
        balle=balle, largeur_px=larg, hauteur_px=haut,
        df_joueurs=df_joueurs)
    court_srv = Court.load(court) if court else None
    classes, alertes, doubles, services = analyser_avec_services(
        classes, alertes, doubles, df_raw,
        fps=fps, hauteur_px=haut, df_joueurs=df_joueurs, court=court_srv)
    print(f"{len(classes)} événements, {len(services)} service(s) détecté(s).")

    identite = IdentiteJoueurs.charger(str(identite_json))
    for w in identite.avertissements:
        print("ATTENTION identité :", w)

    # Affichage du score : ids réels si fournis, sinon "A"/"B" (personnes de l'identité)
    donnees = extraire_score(
        classes=classes,
        services=services,
        fps=fps,
        id_a=id_a if id_a is not None else "A",
        id_b=id_b if id_b is not None else "B",
        joueur_proche_defaut=joueur_proche_defaut,
        identite=identite,
    )
    afficher_donnees(donnees)
    pb = verifier_coherence(donnees)
    print("\nCohérence :", "OK" if not pb else "PROBLÈMES")
    for x in pb:
        print("  -", x)

    if not vers_base:
        return

    from score_vers_base import alimenter_base_score
    from Entity.Service import TennisService
    from Entity import Joueur

    service = TennisService()
    if id_a is None and nom_a:
        prenom, _, nom = nom_a.partition(" ")
        id_a = service.creer_joueur(Joueur(first_name=prenom, last_name=nom or None)).id
    if id_b is None and nom_b:
        prenom, _, nom = nom_b.partition(" ")
        id_b = service.creer_joueur(Joueur(first_name=prenom, last_name=nom or None)).id
    if id_a is None or id_b is None:
        raise SystemExit("Il faut --id-a/--id-b ou --nom-a/--nom-b pour identifier les joueurs en base.")

    match_id = alimenter_base_score(
        classes=classes,
        fps=fps,
        player_a_id=id_a,
        player_b_id=id_b,
        identite=identite,
        services=services,
        joueur_proche_defaut=joueur_proche_defaut,
    )
    print(f"\nMatch inséré : t_match.id = {match_id}")

# ---------------------------------------------------------------- orchestration
def executer_pipeline(
    video_path: str,
    repo_wasb: str,
    weights_wasb: str | None = None,
    proche_initial: str = "A",
    fps: float = 30.0,
    device: str = "cpu",
    score_threshold: float = 0.5,
    max_disp: float = 300.0,
    roi: str | None = None,
    court: str | None = None,
    court_frame: int = 0,
    base_runs_dir: str = "test",
    force: bool = False,
    # options étape 4 / base
    cache: int = 10,
    y_split: float = 520.0,
    marge: float = MARGE_M,
    double: bool = False,
    joueur_proche_defaut: str = "A",
    vers_base: bool = False,
    id_a: int | None = None,
    id_b: int | None = None,
    nom_a: str | None = None,
    nom_b: str | None = None,
) -> Path:
    vid = Path(video_path)
    if not vid.exists():
        raise FileNotFoundError(f"Vidéo introuvable : {vid}")

    sortie_dir = Path(base_runs_dir)
    sortie_dir.mkdir(parents=True, exist_ok=True)
    stem = vid.stem

    # court.json par vidéo : test/court_<nom>.json, sauf --court explicite.
    # S'il manque, on lance models/court.py pour le créer interactivement.
    court_path = Path(court) if court else sortie_dir / f"court_{stem}.json"
    if not court_path.exists():
        creer_court_video(vid, court_path, frame=court_frame)

    ball_csv = sortie_dir / f"{stem}_ball.csv"
    joueurs_csv = sortie_dir / f"{stem}_joueurs.csv"
    annote_video = sortie_dir / f"{stem}_annote.mp4"
    identite_json = sortie_dir / f"identite_{stem}.json"

    etapes = [
        ("1. run_ball", lambda: etape_1_run_ball(
            video_path=vid, sortie_dir=sortie_dir, csv_attendu=ball_csv,
            repo_wasb=repo_wasb, weights_wasb=weights_wasb, device=device,
            score_threshold=score_threshold, max_disp=max_disp,
            roi=roi, court=str(court_path), force=force)),
        ("2. detect_joueur", lambda: etape_2_detect_joueur(
            video_path=vid, ball_csv=ball_csv, joueurs_csv=joueurs_csv,
            annote_video=annote_video, court=str(court_path), force=force)),
        ("3. identite_joueurs", lambda: etape_3_identite_joueurs(
            video_path=vid, joueurs_csv=joueurs_csv, identite_json=identite_json,
            proche_initial=proche_initial, fps=fps, force=force)),
        ("4. score", lambda: etape_4_score(
            ball_csv=ball_csv, joueurs_csv=joueurs_csv, identite_json=identite_json,
            court=str(court_path), fps=fps, cache=cache, y_split=y_split, marge=marge,
            double=double, joueur_proche_defaut=joueur_proche_defaut,
            vers_base=vers_base, id_a=id_a, id_b=id_b,
            nom_a=nom_a, nom_b=nom_b)),
    ]

    for nom, action in etapes:
        try:
            action()
        except Exception as exc:
            print(f"[ERREUR] Échec sur '{nom}' : {exc}")
            traceback.print_exc()
            raise

    print(f"[OK] Pipeline complet terminé dans : {sortie_dir}")
    return sortie_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Orchestrateur : balle -> joueurs -> identité -> score -> BDD.")
    p.add_argument("--video", required=True)
    p.add_argument("--repo", default=".", help="Dossier WASB-SBDT (défaut : répertoire courant)")
    p.add_argument("--weights", default=None, help="Chemin poids WASB (.pth.tar)")
    p.add_argument("--proche-initial", default="A", choices=["A", "B"])
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--score-threshold", type=float, default=0.5)
    p.add_argument("--max-disp", type=float, default=300.0)
    p.add_argument("--roi", default=None)
    p.add_argument("--court", default=None,
                   help="court.json explicite ; défaut : test/court_<video>.json")
    p.add_argument("--court-frame", type=int, default=0,
                   help="frame affichée pour cliquer les coins si court.json manque (défaut 0)")
    p.add_argument("--runs-dir", default="test", help="dossier de sortie unique")
    p.add_argument("--force", action="store_true", help="recalcule même si les sorties existent")
    # étape 4
    p.add_argument("--cache", type=int, default=10)
    p.add_argument("--y-split", type=float, default=520.0)
    p.add_argument("--marge", type=float, default=MARGE_M)
    p.add_argument("--double", action="store_true")
    p.add_argument("--joueur-proche-defaut", default="A", choices=["A", "B"])
    # base
    p.add_argument("--vers-base", action="store_true", help="insère le match dans PostgreSQL")
    p.add_argument("--id-a", type=int, default=None)
    p.add_argument("--id-b", type=int, default=None)
    p.add_argument("--nom-a", default=None, help="crée le joueur A : 'Prenom Nom'")
    p.add_argument("--nom-b", default=None, help="crée le joueur B : 'Prenom Nom'")
    args = p.parse_args()

    executer_pipeline(
        video_path=args.video,
        repo_wasb=args.repo,
        weights_wasb=args.weights,
        proche_initial=args.proche_initial,
        fps=args.fps,
        device=args.device,
        score_threshold=args.score_threshold,
        max_disp=args.max_disp,
        roi=args.roi,
        court=args.court,
        court_frame=args.court_frame,
        base_runs_dir=args.runs_dir,
        force=args.force,
        cache=args.cache,
        y_split=args.y_split,
        marge=args.marge,
        double=args.double,
        joueur_proche_defaut=args.joueur_proche_defaut,
        vers_base=args.vers_base,
        id_a=args.id_a,
        id_b=args.id_b,
        nom_a=args.nom_a,
        nom_b=args.nom_b,
    )


if __name__ == "__main__":
    main()
