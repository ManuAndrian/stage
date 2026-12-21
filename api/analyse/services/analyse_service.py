"""api/services/analyse_service.py — vidéo + court.json -> score en JSON, sans CSV conservé.

Mêmes étapes que analyse/run_analyse.py (balle -> joueurs -> identité -> séparation -> services ->
extraction_score), mais les DataFrames restent en mémoire. Les scripts de détection qui écrivent
encore des CSV sont appelés dans un dossier temporaire, supprimé automatiquement.

Les ids du résultat sont "A" / "B" : ils sont remplacés par les vrais t_joueur.id au moment de
l'enregistrement en base (score_vers_base.donnees_depuis_json).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

import io
import time
import zipfile

import requests
from dotenv import load_dotenv

import os
import cv2
import pandas as pd

def _trouver_racine() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "run_video_thr05.py").exists():
            return p
    raise RuntimeError("Racine du projet introuvable")


RACINE = _trouver_racine()
load_dotenv(RACINE / ".env")          # <-- ajoute cette ligne
ANALYSE = RACINE / "analyse"


for _p in (str(RACINE), str(ANALYSE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chemins  # noqa: F401,E402  (ajoute models/, analyse/ et les sous-dossiers à sys.path)

from separation import (Balle, charger_court, filtrer_balles,   # noqa: E402
                        charger_homographie_court, separer, Court, MARGE_M)
from fusion import analyser_avec_services                        # noqa: E402
from extraction_score import extraire_score                      # noqa: E402
from id_joueur import IdentiteJoueurs                            # noqa: E402

SCRIPT_BALLE = RACINE / "run_video_thr05.py"

GPU_URL = os.environ.get("GPU_URL", "").rstrip("/")
GPU_TOKEN = os.environ.get("GPU_TOKEN", "")
_HEADERS_GPU = {"x-token": GPU_TOKEN, "ngrok-skip-browser-warning": "1"}


def _gpu_dispo() -> bool:
    """Vrai si le serveur Colab répond."""
    if not GPU_URL:
        return False
    try:
        return requests.get(f"{GPU_URL}/health", headers=_HEADERS_GPU, timeout=5).ok
    except requests.RequestException:
        return False


def detecter_sur_gpu(video: Path, court_json: Path,
                     on_progress: Callable[[int, str], None] = lambda p, m: None):
    """Envoie vidéo + court au serveur Colab, renvoie (df_balle, df_joueurs)."""
    with open(video, "rb") as fv, open(court_json, "rb") as fc:
        r = requests.post(f"{GPU_URL}/jobs", headers=_HEADERS_GPU,
                          files={"video": fv, "court": fc}, timeout=3600)
    r.raise_for_status()
    jid = r.json()["job_id"]

    # Le calcul distant peut durer longtemps : on tolère les micro-coupures
    # (ngrok, réseau) en réessayant avant d'abandonner.
    echecs = 0
    while True:
        try:
            s = requests.get(f"{GPU_URL}/jobs/{jid}", headers=_HEADERS_GPU, timeout=30).json()
            echecs = 0
        except requests.RequestException:
            echecs += 1
            if echecs >= 12:                      # ~1 min sans réponse -> abandon
                raise
            time.sleep(5)
            continue
        if s["state"] == "done":
            break
        if s["state"] == "error":
            detail = s.get("error") or s.get("output") or ""
            raise RuntimeError(f"GPU distant : {s['step']}" + (f" — {detail}" if detail else ""))
        on_progress(25, f"GPU distant : {s['step']}")
        time.sleep(5)

    z = requests.get(f"{GPU_URL}/jobs/{jid}/resultat", headers=_HEADERS_GPU, timeout=300)
    z.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(z.content)) as arc:
        return pd.read_csv(arc.open("ball.csv")), pd.read_csv(arc.open("joueurs.csv"))


POIDS_WASB = RACINE / "pretrained_weights" / "wasb_tennis_best.pth.tar"

# ------------------------------------------------------------------ utilitaires
def _meta_video(video: Path) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if largeur <= 0 or hauteur <= 0:
        raise RuntimeError(f"Vidéo illisible : {video}")
    return (fps if fps and fps > 0 else 30.0), largeur, hauteur



POIDS_WASB = RACINE / "pretrained_weights" / "wasb_tennis_best.pth.tar"



def _trouver_poids_wasb() -> Path:
    env_poids = os.environ.get("WASB_WEIGHTS")
    if env_poids:
        p = Path(env_poids)
        if p.exists():
            return p
    for dossier in ("pretrained_weigths", "pretrained_weights"):
        p = RACINE / dossier / "wasb_tennis_best.pth.tar"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Poids WASB introuvables dans {RACINE} (pretrained_weigths / pretrained_weights)"
    )


def detecter_balle(video: Path, court_json: Path, device: str = "cpu") -> pd.DataFrame:
    poids_wasb = _trouver_poids_wasb()
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            sys.executable, "-u", str(SCRIPT_BALLE),
            "--repo", str(RACINE),
            "--video", str(video.resolve()),
            "--out", tmp,
            "--device", device,
            "--score-threshold", "0.5",
            "--max-disp", "300",
            "--court", str(court_json.resolve()),
            "--weights", str(poids_wasb),
            "--no-overlay",
        ]

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        tail_lignes: list[str] = []
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        try:
            assert proc.stdout is not None
            for ligne in proc.stdout:
                texte = ligne.rstrip("\r\n")
                # Redirigé vers worker.log via le stdout/stderr du worker
                sys.stdout.write(texte + "\n")
                sys.stdout.flush()
                tail_lignes.append(texte)
                if len(tail_lignes) > 40:
                    tail_lignes.pop(0)
        finally:
            returncode = proc.wait()

        if returncode != 0:
            extrait = "\n".join(tail_lignes[-20:])
            raise RuntimeError(
                f"Détection balle échouée (code {returncode}) :\n{extrait}"
            )

        csv_balle = Path(tmp) / f"{video.stem}_ball.csv"
        if not csv_balle.exists():
            fichiers = [p.name for p in Path(tmp).iterdir()]
            raise FileNotFoundError(
                f"{csv_balle.name} non produit (fichiers dans tmp : {fichiers})"
            )
        return pd.read_csv(csv_balle)

def detecter_joueurs(video: Path, court_json: Path) -> pd.DataFrame:
    from detect_joueur import main as detect_joueur_main
    with tempfile.TemporaryDirectory() as tmp:
        csv_out = Path(tmp) / "joueurs.csv"
        detect_joueur_main(str(video), str(csv_out), None, str(court_json), annoter=False)
        if not csv_out.exists():
            raise FileNotFoundError("Détection joueurs : CSV non produit")
        return pd.read_csv(csv_out)


# ------------------------------------------------------------------ analyse complète
def analyser_en_memoire(
    video: Path,
    court_json: Path,
    obtenir_proche_initial: Callable[[], str],
    y_split: float = 520.0,
    cache: int = 10,
    marge: float = MARGE_M,
    double: bool = False,
    device: str = "cpu",
    on_progress: Callable[[int, str], None] = lambda pct, msg: None,
    obtenir_ids_base: Callable[[], tuple[int, int]] | None = None,
) -> dict:
    """Retourne un dict JSON-sérialisable : sets, jeux, points, winner_id, status, alertes...
    Si obtenir_ids_base est fourni, le match est aussi enregistré en base (match_id)."""
    video, court_json = Path(video), Path(court_json)
    fps, larg, haut = _meta_video(video)
    court_s = str(court_json)

    df_raw = df_joueurs = None
    if _gpu_dispo():
        try:
            on_progress(15, "Détection sur GPU distant (Colab)")
            df_raw, df_joueurs = detecter_sur_gpu(video, court_json, on_progress)
            on_progress(40, "Détections reçues du GPU (Colab)")
        except Exception as e:
            print(f"GPU distant en échec ({e}) : repli sur le CPU local", flush=True)
            on_progress(15, "GPU indisponible : détection sur CPU local")
    else:
        print("GPU distant indisponible : calcul local", flush=True)
        on_progress(15, "GPU indisponible : détection sur CPU local")
    if df_raw is None:
        df_raw = detecter_balle(video, court_json, device)
        on_progress(40, "Détection des joueurs (CPU local)")
        df_joueurs = detecter_joueurs(video, court_json)

    on_progress(55, "Identité des joueurs")
    proche_initial = obtenir_proche_initial()        # bloque tant que le choix n'est pas fait

    on_progress(60, "Identité des joueurs")
    identite = IdentiteJoueurs.depuis_video(
        video=str(video), df_joueurs=df_joueurs,
        proche_initial=proche_initial, fps=fps)
    avertissements = list(getattr(identite, "avertissements", []) or [])

    on_progress(70, "Rebonds, frappes et services")
    df_raw = filtrer_balles(df_raw, H_px2m=charger_homographie_court(court_s),
                            v_max_px=140.0, max_trou_interp=15)
    vis = df_raw[(df_raw["visible"] == 1) & df_raw["x"].notna() & df_raw["y"].notna()]
    if "source" in vis.columns:
        vis = vis[vis["source"].astype(str) != "interp"]
    balle = Balle(vis["frame"].astype(int).tolist(),
                  vis["x"].astype(float).tolist(),
                  vis["y"].astype(float).tolist(), fps=fps)
    evts = balle.detecter_rebonds(cache=cache, min_z=4, continuite_x=False, ecart_min=3)

    classes, alertes, doubles = separer(
        evts, fps, y_split, charger_court(court_s), not double, marge,
        balle=balle, largeur_px=larg, hauteur_px=haut, df_joueurs=df_joueurs)
    classes, alertes, doubles, services = analyser_avec_services(
        classes, alertes, doubles, df_raw, fps=fps, hauteur_px=haut,
        df_joueurs=df_joueurs, court=Court.load(court_s))

    on_progress(90, "Calcul du score")
    donnees = extraire_score(
        classes=classes, services=services, fps=fps,
        id_a="A", id_b="B",
        joueur_proche_defaut=proche_initial,
        identite=identite)

    # Enregistrement en base (comme --vers-base dans run_analyse.py)
    match_id = None
    if obtenir_ids_base is not None:
        on_progress(95, "Enregistrement en base")
        from score_vers_base import alimenter_base_score
        id_a, id_b = obtenir_ids_base()
        match_id = alimenter_base_score(
            classes=classes,
            fps=fps,
            player_a_id=id_a,
            player_b_id=id_b,
            identite=identite,
            services=services,
            joueur_proche_defaut=proche_initial,
        )

    resultat = donnees.to_dict()
    resultat.update(
        alertes=list(donnees.alertes) + [f"identité : {w}" for w in avertissements],
        points_indetermines=donnees.points_indetermines,
        serveur_initial=donnees.serveur_initial,
        fps=fps,
        nb_evenements=len(classes),
        nb_services=len(services),
        match_id=match_id,
    )
    return json.loads(json.dumps(resultat, default=str))    