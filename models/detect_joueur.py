"""
detect_joueur.py : détecte les 2 joueurs avec YOLO, écrit joueurs.csv ET la vidéo annotée, en un seul passage.

Prérequis : court.json  (python court.py video.mp4)
Usage     : python detect_joueur.py video.mp4
Sorties   : joueurs.csv  et  video_annotee.mp4
"""
import csv
import sys

import cv2
import numpy as np
from ultralytics import YOLO

# Fonctionne en package (from .court) ET en script direct (from court)
try:
    from .court import Court
except ImportError:
    from court import Court

# ---------------- RÉGLAGES ----------------
FICHIER_COURT = "court.json"
DOSSIER_SORTIE = "test"

MODELE = "yolov8s.pt"        # "yolov8n.pt" plus rapide, "yolov8x.pt" plus précis
PAS = 2                      # 1 image analysée sur PAS (cohérent avec pas_max_m(ecart_images=2))
CONFIANCE = 0.3
MARGE_M = 2.0                # tolérance autour du court (ignore ramasseurs, public...)
MAX_IMAGES = None            # ex. 300 pour tester sur un extrait ; None = toute la vidéo

# Côté -> étiquette. "proche" = côté caméra (y >= filet). À inverser si besoin.
ETIQUETTE_PAR_COTE = {"proche": "A", "lointain": "B"}
COULEURS = {"A": (0, 200, 0), "B": (0, 120, 255)}    # BGR : A vert, B orange

# Annotation
DESSINER_LIGNES_COURT = True
AFFICHER_MINI_CARTE = True
PX_PAR_M_CARTE = 20
NB_TRACE = 20                # nombre de positions passées dans la traînée, 0 = aucune


# ---------------- 1. DÉTECTION YOLO ----------------
def pieds_depuis_boite(x1, y1, x2, y2):
    """Les pieds = milieu du bas de la boîte (en pixels)."""
    return ((x1 + x2) / 2, y2)


def pixels_vers_metres(court, pieds_px):
    """(x_px, y_px) -> (x_m, y_m) grâce à l'homographie de court.py."""
    x_m, y_m = court.pixel_to_court([pieds_px])[0]
    return float(x_m), float(y_m)


def detecter_personnes(modele, image, court):
    """Liste des personnes détectées : boîte (px), pieds (px) et pieds (m)."""
    resultat = modele.predict(image, classes=[0], conf=CONFIANCE, verbose=False)[0]
    personnes = []
    for x1, y1, x2, y2 in resultat.boxes.xyxy.cpu().numpy():
        pieds_px = pieds_depuis_boite(x1, y1, x2, y2)
        x_m, y_m = pixels_vers_metres(court, pieds_px)
        personnes.append({"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                          "pieds_px": pieds_px, "x_m": x_m, "y_m": y_m})
    return personnes


# ---------------- 2. CHOIX DES 2 JOUEURS ----------------
def est_sur_le_court(court, p):
    """Vrai si les pieds sont sur le court (double, avec marge)."""
    return court.est_dedans(p["pieds_px"], simple=False, marge=MARGE_M)


def distance(p, precedent):
    return float(np.hypot(p["x_m"] - precedent["x_m"], p["y_m"] - precedent["y_m"]))


def hauteur_boite(p):
    return p["y2"] - p["y1"]


def choisir_joueur(candidats, precedent):
    """Le plus proche de la position précédente ; au début, le plus grand."""
    if not candidats:
        return None
    if precedent is not None:
        return min(candidats, key=lambda p: distance(p, precedent))
    return max(candidats, key=hauteur_boite)


def choisir_les_joueurs(court, personnes, precedents):
    """Retourne {"proche": personne ou None, "lointain": personne ou None}."""
    sur_court = [p for p in personnes if est_sur_le_court(court, p)]
    choix = {}
    for cote in ("proche", "lointain"):
        candidats = [p for p in sur_court if court.cote((p["x_m"], p["y_m"])) == cote]
        choix[cote] = choisir_joueur(candidats, precedents.get(cote))
    return choix


# ---------------- 3. ANNOTATION ----------------
def dessiner_boite(image, etiquette, p):
    x1, y1, x2, y2 = int(p["x1"]), int(p["y1"]), int(p["x2"]), int(p["y2"])
    couleur = COULEURS[etiquette]
    cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 2)
    cv2.putText(image, f"Joueur {etiquette}", (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)


def dessiner_trace(image, etiquette, trace):
    """Traînée des dernières positions des pieds (en pixels)."""
    for a, b in zip(trace[:-1], trace[1:]):
        cv2.line(image, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), COULEURS[etiquette], 2)


def creer_mini_carte(court, choix):
    """Court vu de dessus avec un point par joueur."""
    carte = court.vue_dessus(px_par_m=PX_PAR_M_CARTE)
    for cote, p in choix.items():
        if p is None:
            continue
        etiquette = ETIQUETTE_PAR_COTE[cote]
        centre = (int((p["x_m"] + 1) * PX_PAR_M_CARTE), int((p["y_m"] + 1) * PX_PAR_M_CARTE))
        cv2.circle(carte, centre, 7, COULEURS[etiquette], -1)
        cv2.putText(carte, etiquette, (centre[0] + 9, centre[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return carte


def coller_mini_carte(image, carte):
    """Colle la mini-carte en bas à droite."""
    h, w = image.shape[:2]
    ch, cw = carte.shape[:2]
    if ch + 10 > h or cw + 10 > w:
        return
    image[h - ch - 10:h - 10, w - cw - 10:w - 10] = carte


def annoter_image(image, court, choix, traces, numero):
    sortie = court.dessiner(image) if DESSINER_LIGNES_COURT else image.copy()
    for cote, p in choix.items():
        etiquette = ETIQUETTE_PAR_COTE[cote]
        dessiner_trace(sortie, etiquette, traces[cote])
        if p is not None:
            dessiner_boite(sortie, etiquette, p)
    if AFFICHER_MINI_CARTE:
        coller_mini_carte(sortie, creer_mini_carte(court, choix))
    cv2.putText(sortie, f"image {numero}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return sortie


# ---------------- 4. VIDÉO ----------------
def ouvrir_video(chemin):
    video = cv2.VideoCapture(chemin)
    if not video.isOpened():
        sys.exit(f"Impossible de lire {chemin}")
    return video


def creer_ecrivain(video, chemin_sortie):
    fps = video.get(cv2.CAP_PROP_FPS) or 25
    w = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cv2.VideoWriter(chemin_sortie, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))


# ---------------- 5. CSV ----------------
COLONNES = ["joueur", "frame_csv", "x_m", "y_m", "x1", "y1", "x2", "y2"]


def creer_ligne(etiquette, numero, p):
    return {"joueur": etiquette, "frame_csv": numero,
            "x_m": round(p["x_m"], 3), "y_m": round(p["y_m"], 3),
            "x1": round(p["x1"], 1), "y1": round(p["y1"], 1),
            "x2": round(p["x2"], 1), "y2": round(p["y2"], 1)}


def ecrire_csv(lignes, chemin):
    with open(chemin, "w", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES)
        ecrivain.writeheader()
        ecrivain.writerows(lignes)


# ---------------- 6. PROGRAMME PRINCIPAL ----------------
def mettre_a_jour_traces(traces, choix):
    """Ajoute la position des pieds de chaque joueur à sa traînée."""
    for cote, p in choix.items():
        if p is not None:
            traces[cote].append(p["pieds_px"])
            traces[cote][:] = traces[cote][-NB_TRACE:] if NB_TRACE > 0 else []


def main(chemin_video, chemin_csv=None, chemin_video_out=None,
         chemin_court=FICHIER_COURT):
    import os
    base = os.path.splitext(os.path.basename(chemin_video))[0]
    chemin_csv = chemin_csv or os.path.join(DOSSIER_SORTIE, f"{base}_joueurs.csv")
    chemin_video_out = chemin_video_out or os.path.join(DOSSIER_SORTIE, f"{base}_annote.mp4")

    court = Court.load(chemin_court)
    modele = YOLO(MODELE)
    video = ouvrir_video(chemin_video)
    ecrivain = creer_ecrivain(video, chemin_video_out)

    lignes = []
    precedents = {}                                   # dernière position connue de chaque côté
    traces = {"proche": [], "lointain": []}
    choix = {"proche": None, "lointain": None}        # dernier choix (réutilisé entre 2 analyses)

    numero = 0
    while MAX_IMAGES is None or numero < MAX_IMAGES:
        ok, image = video.read()
        if not ok:
            break

        if numero % PAS == 0:                         # image analysée
            personnes = detecter_personnes(modele, image, court)
            choix = choisir_les_joueurs(court, personnes, precedents)
            for cote, p in choix.items():
                if p is None:
                    continue
                precedents[cote] = p
                lignes.append(creer_ligne(ETIQUETTE_PAR_COTE[cote], numero, p))
            mettre_a_jour_traces(traces, choix)

        ecrivain.write(annoter_image(image, court, choix, traces, numero))
        if numero % 100 == 0:
            print(f"image {numero}...")
        numero += 1

    video.release()
    ecrivain.release()
    ecrire_csv(lignes, chemin_csv)
    print(f"{len(lignes)} lignes écrites dans {chemin_csv}")
    print(f"Vidéo annotée : {chemin_video_out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage : python detect_joueur.py video.mp4 [joueurs.csv] [video_annotee.mp4] [court.json]")
    main(sys.argv[1],
         sys.argv[2] if len(sys.argv) > 2 else None,
         sys.argv[3] if len(sys.argv) > 3 else None,
         sys.argv[4] if len(sys.argv) > 4 else FICHIER_COURT)