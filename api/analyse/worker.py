import json
import sys
import time
import traceback

import torch

from api.analyse.services.job_service import (
    chemins,
    ecrire_statut,
    lire_joueurs,
)
from bdd.conn.db_connexion import get_connection
from api.analyse.services.analyse_service import analyser_en_memoire
from api.analyse.services.job_service import lier_video_au_match

ATTENTE_MAX_S = 24 * 3600        # abandonne après 24 h sans choix de joueurs
PAUSE_S = 3

ETATS = ("created", "uploaded", "court_ok", "running", "attente_joueurs",
         "review_ready", "saved", "error")

def _log(job_id, msg):
    print(f"[JOB {job_id[:8]}] {msg}", flush=True)


def attendre_joueurs(job_id):
    """Retourne le choix des joueurs (joueurs.json).
    Tant qu'il n'existe pas, le job reste en 'attente_joueurs'."""
    debut = time.time()
    signale = False
    while True:
        choix = lire_joueurs(job_id)
        if choix:
            if signale:
                ecrire_statut(job_id, "running", 60, "Joueurs reçus, reprise de l'analyse")
                _log(job_id, "choix des joueurs reçu, reprise")
            return choix
        if not signale:
            ecrire_statut(job_id, "attente_joueurs", 55, "En attente du choix des joueurs")
            _log(job_id, "en attente du choix des joueurs")
            signale = True
        if time.time() - debut > ATTENTE_MAX_S:
            raise TimeoutError("Aucun choix de joueurs reçu en 24 h")
        time.sleep(PAUSE_S)

def main(job_id):
    p = chemins(job_id)
    try:
        _log(job_id, "démarrage de l'analyse")
        court = json.loads(p["court"].read_text(encoding="utf-8"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _log(job_id, f"appareil : {device}")

        def progression(pct, msg):
            ecrire_statut(job_id, "running", pct, msg)
            _log(job_id, f"{pct}% : {msg}")

        def ids_base():
            c = attendre_joueurs(job_id)
            return c["id_a"], c["id_b"]

        res = analyser_en_memoire(
            p["video"], p["court"],
            obtenir_proche_initial=lambda: attendre_joueurs(job_id)["proche_initial"],
            obtenir_ids_base=ids_base,                      # <-- l'ajout
            double=court.get("double", court.get("kind") == "doubles"),
            device=device,
            on_progress=progression,
        )

        if res.get("match_id"):
                     lier_video_au_match(job_id, res["match_id"], get_connection)

        p["result"].write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        ecrire_statut(job_id, "saved", 100, f"Enregistré en base (match {res.get('match_id')})")
        _log(job_id, f"TERMINÉ, match {res.get('match_id')}")
    except Exception as exc:
        traceback.print_exc()
        ecrire_statut(job_id, "error", 0, "Échec de l'analyse", erreur=str(exc))
        _log(job_id, f"ERREUR : {exc}")
        raise

if __name__ == "__main__":
    main(sys.argv[1])