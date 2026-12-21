import json
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

import cv2

def _trouver_racine() -> Path:
    """Remonte jusqu'au dossier qui contient le dossier `api`."""
    for p in Path(__file__).resolve().parents:
        if (p / "api").is_dir():
            return p
    raise RuntimeError("Dossier racine contenant `api/` introuvable")

RACINE = _trouver_racine()

JOBS_DIR = Path(os.environ.get("JOBS_DIR", RACINE / "api" / "storage"))
FICHIER_COURT_DEFAUT = JOBS_DIR / "court_defaut.json"

EXTENSIONS_OK = {".mp4", ".mov", ".avi", ".mkv"}
TAILLE_MAX_OCTETS = 4 * 1024**3          # 4 Go, à ajuster
_ID_OK = re.compile(r"^[0-9a-f]{32}$")


ETATS = ("created", "uploaded", "court_ok", "running", "attente_joueurs",
         "review_ready", "saved", "error")


class JobIntrouvable(Exception):
    pass


class VideoInvalide(Exception):
    pass


def dossier_job(job_id: str) -> Path:
    """Refuse tout id qui n'est pas un uuid hex (évite ../ dans l'URL)."""
    if not _ID_OK.match(job_id):
        raise JobIntrouvable(job_id)
    return JOBS_DIR / job_id


def chemins(job_id: str) -> dict:
    d = dossier_job(job_id)
    return {
        "dir": d,
        "video": d / "video.mp4",
        "court": d / "court.json",
        "result": d / "result.json",
        "statut": d / "status.json",
        "joueurs": d / "joueurs.json",
    }


def ecrire_statut(job_id, etat, progression, etape, erreur=None, extra=None):
    p = chemins(job_id)["statut"]
    video_prec = None
    if p.exists():
        try:
            video_prec = json.loads(p.read_text(encoding="utf-8")).get("video")
        except (ValueError, OSError):
            pass
    payload = {
        "job_id": job_id,
        "state": etat,
        "progress": progression,
        "step": etape,
        "error": erreur,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    if video_prec:
        payload["video"] = video_prec
    if extra:
        payload.update(extra)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def lire_statut(job_id: str) -> dict:
    p = chemins(job_id)["statut"]
    if not p.exists():
        raise JobIntrouvable(job_id)
    return json.loads(p.read_text(encoding="utf-8"))


def creer_job() -> str:
    job_id = uuid.uuid4().hex
    dossier_job(job_id).mkdir(parents=True, exist_ok=False)
    ecrire_statut(job_id, "created", 0, "Job créé")
    return job_id


def _meta_video(video: Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise VideoInvalide("Vidéo illisible")
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if w <= 0 or h <= 0 or n <= 0:
        raise VideoInvalide("Vidéo vide ou corrompue")
    return {"fps": fps if fps and fps > 0 else 30.0, "frames": n, "width": w, "height": h,
            "duree_s": round(n / fps, 1) if fps and fps > 0 else None}


def enregistrer_video(job_id: str, flux, nom_fichier: str) -> dict:
    """Écrit le flux (UploadFile.file) sur disque par blocs, puis vérifie qu'OpenCV la lit."""
    if Path(nom_fichier or "").suffix.lower() not in EXTENSIONS_OK:
        raise VideoInvalide(f"Format non accepté (autorisés : {', '.join(sorted(EXTENSIONS_OK))})")
    dest = chemins(job_id)["video"]
    total = 0
    try:
        with open(dest, "wb") as out:
            while bloc := flux.read(1024 * 1024):
                total += len(bloc)
                if total > TAILLE_MAX_OCTETS:
                    raise VideoInvalide("Fichier trop volumineux")
                out.write(bloc)
        meta = _meta_video(dest)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    ecrire_statut(job_id, "uploaded", 5, "Vidéo reçue", extra={"video": meta})
    return meta


def supprimer_job(job_id: str) -> None:
    d = dossier_job(job_id)
    if not d.exists():
        raise JobIntrouvable(job_id)
    shutil.rmtree(d)


class CourtInvalide(Exception):
         pass


def extraire_image(job_id: str, index: int = 0) -> bytes:
    """JPEG de l'image `index` de la vidéo du job."""
    video = chemins(job_id)["video"]
    if not video.exists():
        raise JobIntrouvable(job_id)
    cap = cv2.VideoCapture(str(video))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(index, n - 1)))
        ok, img = cap.read()
    finally:
        cap.release()
    if not ok:
        raise VideoInvalide("Image introuvable")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise VideoInvalide("Encodage de l'image impossible")
    return buf.tobytes()


def enregistrer_court(job_id: str, coins_px: list, kind: str = "doubles",
                      double: bool = False) -> None:
    """Écrit court.json. Ordre des coins : 1 lointain gauche, 2 lointain droit,
    3 proche droit, 4 proche gauche (comme models/court.py).
    kind = géométrie des coins cliqués (homographie) ; double = format du match
    (lignes de verdict dedans/dehors), comme --double de run_analyse.py."""
    statut = lire_statut(job_id)
    meta = statut.get("video")
    if not meta:
        raise CourtInvalide("Aucune vidéo dans ce job")
    if kind not in ("doubles", "simples"):
        raise CourtInvalide("kind doit valoir 'doubles' ou 'simples'")
    if len(coins_px) != 4:
        raise CourtInvalide("Il faut exactement 4 coins")
    for x, y in coins_px:
        if not (0 <= x <= meta["width"] and 0 <= y <= meta["height"]):
            raise CourtInvalide("Un coin est hors de l'image (coordonnées en pixels de la vidéo)")
    lointain_g, lointain_d, proche_d, proche_g = coins_px
    if not (lointain_g[0] < lointain_d[0] and proche_g[0] < proche_d[0]
            and lointain_g[1] < proche_g[1] and lointain_d[1] < proche_d[1]):
        raise CourtInvalide("Ordre des coins incorrect : lointain G, lointain D, proche D, proche G")

    p = chemins(job_id)["court"]
    payload = {"kind": kind, "double": bool(double), "coins_px": coins_px,
               "largeur": meta["width"], "hauteur": meta["height"]}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    enregistrer_court_defaut(payload)
    ecrire_statut(job_id, "court_ok", 10, "Court enregistré", extra={"video": meta})


def _lire_fichier_court_defaut() -> dict:
    if not FICHIER_COURT_DEFAUT.exists():
        return {}
    try:
        return json.loads(FICHIER_COURT_DEFAUT.read_text(encoding="utf-8")).get("formats", {})
    except (ValueError, OSError):
        return {}


def enregistrer_court_defaut(payload: dict) -> None:
    """Mémorise le court validé pour sa résolution (ex. '1920x1080'),
    pour le proposer automatiquement sur les prochaines vidéos."""
    formats = _lire_fichier_court_defaut()
    cle = f"{payload['largeur']}x{payload['hauteur']}"
    formats[cle] = payload
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FICHIER_COURT_DEFAUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"formats": formats}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, FICHIER_COURT_DEFAUT)


def lire_court_defaut(largeur: int, hauteur: int) -> dict | None:
    """Court mémorisé pour cette résolution, ou None."""
    return _lire_fichier_court_defaut().get(f"{largeur}x{hauteur}")


import subprocess
import sys

class EtatIncorrect(Exception):
    pass


def lancer_analyse(job_id: str, proche_initial: str = "A") -> None:
    """Lance le worker dans un processus séparé. Réservé aux jobs prêts (court_ok) ou en erreur."""
    statut = lire_statut(job_id)
    if statut["state"] not in ("court_ok", "error"):
        raise EtatIncorrect(f"Analyse impossible dans l'état « {statut['state']} » "
                            "(il faut définir le court d'abord)")
    p = chemins(job_id)
    if not p["court"].exists() or not p["video"].exists():
        raise EtatIncorrect("Vidéo ou court manquant")
    ecrire_statut(job_id, "running", 10, "Analyse en file")      # évite un double lancement

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    log = open(p["dir"] / "worker.log", "ab", buffering=0)
    try:
        subprocess.Popen(
            [sys.executable, "-u", "-m", "api.analyse.worker", job_id],
            cwd=str(RACINE),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            close_fds=True,
        )
    finally:
        log.close()

def lire_resultat(job_id: str) -> dict:
    statut = lire_statut(job_id)
    if statut["state"] not in ("review_ready", "saved"):
        raise EtatIncorrect(f"Résultat indisponible (état : {statut['state']})")
    resultat = json.loads(chemins(job_id)["result"].read_text(encoding="utf-8"))
    resultat["statut"] = {k: statut[k] for k in ("state", "progress", "step", "updated_at")}
    return resultat


class JoueursInvalides(Exception):
    pass


def ecrire_joueurs(job_id: str, id_a: int, id_b: int, proche_initial: str) -> dict:
    """Écrit joueurs.json dans le dossier du job. Rien n'est écrit en base."""
    statut = lire_statut(job_id)                      # 404 si le job n'existe pas
    if statut["state"] == "saved":
        raise EtatIncorrect("Ce job est déjà enregistré en base")
    if id_a == id_b:
        raise JoueursInvalides("Les deux joueurs doivent être différents")
    if proche_initial not in ("A", "B"):
        raise JoueursInvalides("proche_initial doit valoir 'A' ou 'B'")
    payload = {"id_a": id_a, "id_b": id_b, "proche_initial": proche_initial}
    p = chemins(job_id)["joueurs"]
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return payload


def lire_joueurs(job_id: str) -> dict | None:
    """Choix des joueurs, ou None s'ils n'ont pas encore été choisis."""
    lire_statut(job_id)
    p = chemins(job_id)["joueurs"]
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))



def lier_video_au_match(job_id: str, match_id: int, get_connection) -> None:
    meta = lire_statut(job_id).get("video") or {}
    sql = """
        UPDATE t_match
        SET video_job_id = %s, video_fps = %s, video_width = %s,
            video_height = %s, video_frames = %s, video_duration_s = %s
        WHERE id = %s;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (job_id, meta.get("fps"), meta.get("width"),
                              meta.get("height"), meta.get("frames"),
                              meta.get("duree_s"), match_id))
        conn.commit()