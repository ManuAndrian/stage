"""
detect_joueur.py : détecte les 2 joueurs avec YOLO (OpenVINO sur CPU si possible),
écrit joueurs.csv et, si demandé, la vidéo annotée.

Prérequis : court.json  (python court.py video.mp4) ; pip install openvino
Usage     : python detect_joueur.py video.mp4
Sorties   : joueurs.csv (colonne `source` : yolo / interp / interp_long)  et  video_annotee.mp4
"""
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Fonctionne en package (from .court) ET en script direct (from court)
try:
    from .court import Court, Y_FILET, LARGEUR_DOUBLE
except ImportError:
    _analyse = str(Path(__file__).resolve().parent.parent)
    if _analyse not in sys.path:
        sys.path.insert(0, _analyse)
    import chemins  # noqa: F401  (ajoute models/ à sys.path)
    from court import Court, Y_FILET, LARGEUR_DOUBLE

# ---------------- RÉGLAGES ----------------
FICHIER_COURT = "court.json"
DOSSIER_SORTIE = "test"

MODELE = "yolov8s.pt"        # "yolov8n.pt" plus rapide, "yolov8x.pt" plus précis
IMGSZ = 1280                 # résolution d'inférence (l'export OpenVINO utilise la même valeur)
PAS = 2                      # 1 image analysée sur PAS (cohérent avec pas_max_m(ecart_images=2))
CONFIANCE = 0.25
CONFIANCE_BAS = 0.05
MARGE_M = 1.2
MARGE_INIT_M = 3.0
MARGE_RECHERCHE_M = 2.5
X_MARGE_LATERAL_M = 0.2
X_MARGE_FOND_M = 1.0
ZONE_FOND_M = 4.0
MAX_IMAGES = None            # ex. 300 pour tester sur un extrait ; None = toute la vidéo

# Moteur d'inférence : "auto" (OpenVINO si possible), "torch" ou "openvino".
# Peut être forcé par la variable d'environnement YOLO_BACKEND.
BACKEND = os.environ.get("YOLO_BACKEND", "auto")

# Récupération d'un joueur perdu
RAYON_RECHERCHE_M = 2.5
RAYON_PAR_MANQUE_M = 0.15
RAYON_RECHERCHE_MAX_M = 6.0
MANQUES_REINIT = 45
RAYON_SOUPLE_M = 2.5
ANALYSES_SOUPLES = 10

# Séparation minimale entre les deux joueurs
DISTANCE_MIN_JOUEURS_M = 4.0
DISTANCE_SUPERPOSITION_M = 1.2
TOL_FILET_M = 0.6

# Interpolation des trous
MAX_TROU_COURT = 20
MAX_TROU_LONG = 90
DEPL_MAX_LONG_M = 3.0

ETIQUETTE_PAR_COTE = {"proche": "A", "lointain": "B"}
COULEURS = {"A": (0, 200, 0), "B": (0, 120, 255)}    # BGR : A vert, B orange

# Annotation
DESSINER_LIGNES_COURT = True
AFFICHER_MINI_CARTE = True
PX_PAR_M_CARTE = 20
NB_TRACE = 20


# ---------------- 0. CHARGEMENT DU MODÈLE (OpenVINO ou PyTorch) ----------------
def _cuda_dispo():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def charger_modele():
    """OpenVINO sur CPU si possible (export fait une seule fois), sinon PyTorch."""
    if BACKEND == "torch" or (BACKEND == "auto" and _cuda_dispo()):
        print("Moteur YOLO : PyTorch", flush=True)
        return YOLO(MODELE)

    dossier_ov = Path(MODELE).with_suffix("").name + "_openvino_model"
    try:
        import openvino  # noqa: F401  (vérifie que le paquet est installé)
        if not os.path.isdir(dossier_ov):
            print(f"Export OpenVINO (une seule fois, imgsz={IMGSZ}) : {dossier_ov}", flush=True)
            YOLO(MODELE).export(format="openvino", imgsz=IMGSZ or 640)
        modele = YOLO(dossier_ov, task="detect")
        print("Moteur YOLO : OpenVINO", flush=True)
        return modele
    except Exception as e:
        if BACKEND == "openvino":
            raise
        print(f"OpenVINO indisponible ({e}) : PyTorch utilisé", flush=True)
        return YOLO(MODELE)


# ---------------- 1. DÉTECTION YOLO ----------------
def pieds_depuis_boite(x1, y1, x2, y2):
    """Les pieds = milieu du bas de la boîte (en pixels)."""
    return ((x1 + x2) / 2, y2)


def pixels_vers_metres(court, pieds_px):
    """(x_px, y_px) -> (x_m, y_m) grâce à l'homographie de court.py."""
    x_m, y_m = court.pixel_to_court([pieds_px])[0]
    return float(x_m), float(y_m)


def detecter_personnes(modele, image, court):
    """Liste des personnes détectées (confiance >= CONFIANCE_BAS) : boîte, pieds (px et m), confiance."""
    options = {"classes": [0], "conf": CONFIANCE_BAS, "verbose": False}
    if IMGSZ:
        options["imgsz"] = IMGSZ
    resultat = modele.predict(image, **options)[0]
    boites = resultat.boxes.xyxy.cpu().numpy()
    confs = resultat.boxes.conf.cpu().numpy()
    personnes = []
    for (x1, y1, x2, y2), conf in zip(boites, confs):
        pieds_px = pieds_depuis_boite(x1, y1, x2, y2)
        x_m, y_m = pixels_vers_metres(court, pieds_px)
        personnes.append({"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                          "pieds_px": pieds_px, "x_m": x_m, "y_m": y_m, "conf": float(conf)})
    return personnes


# ---------------- 2. CHOIX DES 2 JOUEURS ----------------
def _x_en_jeu(p):
    y = p["y_m"]
    au_fond = y <= ZONE_FOND_M or y >= 2 * Y_FILET - ZONE_FOND_M
    marge = X_MARGE_FOND_M if au_fond else X_MARGE_LATERAL_M
    return -marge <= p["x_m"] <= LARGEUR_DOUBLE + marge


def est_sur_le_court(court, p):
    return _x_en_jeu(p) and court.est_dedans(p["pieds_px"], simple=False, marge=MARGE_M)


def extraire_descripteur(p):
    box_w = max(1.0, float(p["x2"]) - float(p["x1"]))
    box_h = max(1.0, float(p["y2"]) - float(p["y1"]))
    return {"x_m": float(p["x_m"]), "y_m": float(p["y_m"]), "ratio_hw": box_h / box_w}


def nouveau_profil(p):
    desc = extraire_descripteur(p)
    return {"x_m": desc["x_m"], "y_m": desc["y_m"], "vx_m": 0.0, "vy_m": 0.0,
            "ratio_hw": desc["ratio_hw"], "manques": 0, "souple": 0}


def _cote_ok(p, ident):
    y = p["y_m"]
    return y >= Y_FILET - TOL_FILET_M if ident == "A" else y <= Y_FILET + TOL_FILET_M


def initialiser_profils_ab(court, personnes):
    sur_court = [p for p in personnes
                 if _x_en_jeu(p)
                 and court.est_dedans(p["pieds_px"], simple=False, marge=MARGE_INIT_M)]
    if not sur_court:
        return {"A": None, "B": None}, {"A": None, "B": None}

    candidats_a = [p for p in sur_court if _cote_ok(p, "A")]
    if not candidats_a:
        return {"A": None, "B": None}, {"A": None, "B": None}
    a = max(candidats_a, key=lambda p: p["y_m"])

    choix = {"A": a, "B": None}
    profils = {"A": nouveau_profil(a), "B": None}
    autres = [p for p in sur_court if p is not a and _cote_ok(p, "B")]
    b = _candidat_cote_oppose(autres, profils["A"])
    if b is not None:
        choix["B"] = b
        profils["B"] = nouveau_profil(b)
    return choix, profils


def cout_joueur_vers_profil(p, profil, dt_s):
    desc = extraire_descripteur(p)
    pred_x = profil["x_m"] + profil["vx_m"] * dt_s
    pred_y = profil["y_m"] + profil["vy_m"] * dt_s
    dist_m = float(np.hypot(desc["x_m"] - pred_x, desc["y_m"] - pred_y))
    diff_ratio = abs(desc["ratio_hw"] - profil["ratio_hw"]) / max(profil["ratio_hw"], 0.1)
    return dist_m + 1.5 * diff_ratio


def mettre_a_jour_profil(profil, p, dt_s, alpha_pos=0.5, alpha_ratio=0.15):
    desc = extraire_descripteur(p)
    if dt_s > 1e-6:
        vx_inst = (desc["x_m"] - profil["x_m"]) / dt_s
        vy_inst = (desc["y_m"] - profil["y_m"]) / dt_s
        if np.hypot(vx_inst, vy_inst) <= 12.0:
            profil["vx_m"] = 0.6 * profil["vx_m"] + 0.4 * vx_inst
            profil["vy_m"] = 0.6 * profil["vy_m"] + 0.4 * vy_inst
    profil["x_m"] = (1.0 - alpha_pos) * profil["x_m"] + alpha_pos * desc["x_m"]
    profil["y_m"] = (1.0 - alpha_pos) * profil["y_m"] + alpha_pos * desc["y_m"]
    profil["ratio_hw"] = (1.0 - alpha_ratio) * profil["ratio_hw"] + alpha_ratio * desc["ratio_hw"]
    return profil


def _position_rival(profils, ident):
    autre = "B" if ident == "A" else "A"
    prof = profils.get(autre)
    if prof is None:
        return None
    return prof["x_m"], prof["y_m"]


def _cout_avec_rival(cout, p, profils, ident):
    rp = _position_rival(profils, ident)
    if rp is None:
        return cout
    d = float(np.hypot(p["x_m"] - rp[0], p["y_m"] - rp[1]))
    if d < DISTANCE_SUPERPOSITION_M:
        return None
    if d < DISTANCE_MIN_JOUEURS_M:
        cout += (DISTANCE_MIN_JOUEURS_M - d) * 2.0
    return cout


def _candidat_cote_oppose(candidats, profil_autre):
    if not candidats:
        return None
    if profil_autre is None:
        return min(candidats, key=lambda p: p["y_m"])
    return max(
        candidats,
        key=lambda p: float(np.hypot(p["x_m"] - profil_autre["x_m"], p["y_m"] - profil_autre["y_m"])),
    )


def identifier_joueurs_ab(court, personnes, profils, dt_s, cout_max=14.0):
    """Retourne ({'A': p, 'B': p}, profils) — identité stable même après échange de camp."""
    stricts = [p for p in personnes if p["conf"] >= CONFIANCE and est_sur_le_court(court, p)]
    if profils.get("A") is None and profils.get("B") is None:
        return initialiser_profils_ab(
            court, [p for p in personnes if p["conf"] >= CONFIANCE])

    choix = {"A": None, "B": None}
    ids_stricts = {id(p) for p in stricts}
    larges = [p for p in personnes
              if id(p) not in ids_stricts and p["conf"] >= CONFIANCE_BAS
              and _x_en_jeu(p)
              and court.est_dedans(p["pieds_px"], simple=False, marge=MARGE_RECHERCHE_M)]

    paires = []
    for ident in ("A", "B"):
        prof = profils.get(ident)
        if prof is None:
            continue
        for p in stricts:
            if not _cote_ok(p, ident):
                continue
            cout = _cout_avec_rival(cout_joueur_vers_profil(p, prof, dt_s), p, profils, ident)
            if cout is not None and cout <= cout_max:
                paires.append((cout, ident, p))
        manques = prof.get("manques", 0)
        if manques > 0 or prof.get("souple", 0) > 0:
            rayon = min(RAYON_RECHERCHE_M + RAYON_PAR_MANQUE_M * manques, RAYON_RECHERCHE_MAX_M)
            if prof.get("souple", 0) > 0:
                rayon = max(rayon, RAYON_SOUPLE_M)
            for p in stricts + larges:
                if not _cote_ok(p, ident):
                    continue
                d = float(np.hypot(p["x_m"] - prof["x_m"], p["y_m"] - prof["y_m"]))
                if d <= rayon:
                    cout = _cout_avec_rival(cout_joueur_vers_profil(p, prof, dt_s), p, profils, ident)
                    if cout is not None:
                        paires.append((cout, ident, p))

    paires.sort(key=lambda item: item[0])
    idents_assignes, cands_assignes = set(), set()
    for cout, ident, p in paires:
        if ident in idents_assignes or id(p) in cands_assignes:
            continue
        idents_assignes.add(ident)
        cands_assignes.add(id(p))
        choix[ident] = p
        profils[ident] = mettre_a_jour_profil(profils[ident], p, dt_s)

    for ident in ("A", "B"):
        prof = profils.get(ident)
        if choix[ident] is None and (prof is None or prof.get("manques", 0) > MANQUES_REINIT):
            restants = [p for p in stricts
                        if id(p) not in cands_assignes
                        and _cote_ok(p, ident)
                        and _cout_avec_rival(0.0, p, profils, ident) is not None]
            if prof is not None:
                restants = [
                    p for p in restants
                    if float(np.hypot(p["x_m"] - prof["x_m"], p["y_m"] - prof["y_m"]))
                    <= RAYON_RECHERCHE_MAX_M
                ]
            if restants:
                autre = "B" if ident == "A" else "A"
                p = _candidat_cote_oppose(restants, profils.get(autre))
                if p is None:
                    continue
                choix[ident] = p
                cands_assignes.add(id(p))
                profils[ident] = nouveau_profil(p)

    for ident in ("A", "B"):
        prof = profils.get(ident)
        if prof is None:
            continue
        if choix[ident] is None:
            prof["manques"] = prof.get("manques", 0) + 1
        else:
            if prof.get("manques", 0) > 0:
                prof["souple"] = ANALYSES_SOUPLES
            else:
                prof["souple"] = max(prof.get("souple", 0) - 1, 0)
            prof["manques"] = 0

    return choix, profils


def cote_actuel_joueur(court, p):
    if p is None:
        return None
    return court.cote((p["x_m"], p["y_m"]))


def distance(p, precedent):
    return float(np.hypot(p["x_m"] - precedent["x_m"], p["y_m"] - precedent["y_m"]))


def hauteur_boite(p):
    return p["y2"] - p["y1"]


def choisir_joueur(candidats, precedent):
    if not candidats:
        return None
    if precedent is not None:
        return min(candidats, key=lambda p: distance(p, precedent))
    return max(candidats, key=hauteur_boite)


def choisir_les_joueurs(court, personnes, precedents):
    sur_court = [p for p in personnes if est_sur_le_court(court, p)]
    choix = {}
    for cote in ("proche", "lointain"):
        candidats = [p for p in sur_court if court.cote((p["x_m"], p["y_m"])) == cote]
        choix[cote] = choisir_joueur(candidats, precedents.get(cote))
    return choix


# ---------------- 3. INTERPOLATION DES TROUS ----------------
def interpoler_trous(suivi, court, pas=PAS, max_court=MAX_TROU_COURT, max_long=MAX_TROU_LONG,
                     depl_max_m=DEPL_MAX_LONG_M):
    non_combles = []
    frames = sorted(suivi)
    for ident in ("A", "B"):
        vus = [f for f in frames if suivi[f][ident] is not None]
        for f0, f1 in zip(vus[:-1], vus[1:]):
            duree = f1 - f0 - pas
            if duree <= 0:
                continue
            p0, p1 = suivi[f0][ident], suivi[f1][ident]
            depl = float(np.hypot(p1["x_m"] - p0["x_m"], p1["y_m"] - p0["y_m"]))
            if duree <= max_court:
                source = "interp"
            elif duree <= max_long and depl <= depl_max_m:
                source = "interp_long"
            else:
                non_combles.append((ident, f0, f1, duree))
                continue
            for f in range(f0 + pas, f1, pas):
                if f not in suivi:
                    continue
                t = (f - f0) / (f1 - f0)
                boite = {k: (1.0 - t) * p0[k] + t * p1[k] for k in ("x1", "y1", "x2", "y2")}
                pieds = pieds_depuis_boite(boite["x1"], boite["y1"], boite["x2"], boite["y2"])
                x_m, y_m = pixels_vers_metres(court, pieds)
                suivi[f][ident] = {**boite, "pieds_px": pieds, "x_m": x_m, "y_m": y_m,
                                   "conf": 0.0, "source": source}
    return non_combles


# ---------------- 4. ANNOTATION ----------------
def dessiner_boite(image, etiquette, p):
    x1, y1, x2, y2 = int(p["x1"]), int(p["y1"]), int(p["x2"]), int(p["y2"])
    couleur = COULEURS[etiquette]
    interp = p.get("source", "yolo") != "yolo"
    cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 1 if interp else 2)
    texte = f"Joueur {etiquette}" + (" (interp)" if interp else "")
    cv2.putText(image, texte, (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)


def dessiner_trace(image, etiquette, trace):
    for a, b in zip(trace[:-1], trace[1:]):
        cv2.line(image, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), COULEURS[etiquette], 2)


def creer_mini_carte(court, choix):
    carte = court.vue_dessus(px_par_m=PX_PAR_M_CARTE)
    for ident, p in choix.items():
        if p is None:
            continue
        centre = (int((p["x_m"] + 1) * PX_PAR_M_CARTE), int((p["y_m"] + 1) * PX_PAR_M_CARTE))
        cv2.circle(carte, centre, 7, COULEURS[ident], -1)
        cv2.putText(carte, ident, (centre[0] + 9, centre[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return carte


def coller_mini_carte(image, carte):
    h, w = image.shape[:2]
    ch, cw = carte.shape[:2]
    if ch + 10 > h or cw + 10 > w:
        return
    image[h - ch - 10:h - 10, w - cw - 10:w - 10] = carte


def annoter_image(image, court, choix, traces, numero):
    sortie = court.dessiner(image) if DESSINER_LIGNES_COURT else image.copy()
    for ident, p in choix.items():
        dessiner_trace(sortie, ident, traces[ident])
        if p is not None:
            dessiner_boite(sortie, ident, p)
    if AFFICHER_MINI_CARTE:
        coller_mini_carte(sortie, creer_mini_carte(court, choix))
    cv2.putText(sortie, f"image {numero}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return sortie


# ---------------- 5. VIDÉO ----------------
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


# ---------------- 6. CSV ----------------
COLONNES = ["joueur", "frame_csv", "x_m", "y_m", "x1", "y1", "x2", "y2", "source"]


def creer_ligne(etiquette, numero, p):
    return {"joueur": etiquette, "frame_csv": numero,
            "x_m": round(p["x_m"], 3), "y_m": round(p["y_m"], 3),
            "x1": round(p["x1"], 1), "y1": round(p["y1"], 1),
            "x2": round(p["x2"], 1), "y2": round(p["y2"], 1),
            "source": p.get("source", "yolo")}


def ecrire_csv(lignes, chemin):
    with open(chemin, "w", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES)
        ecrivain.writeheader()
        ecrivain.writerows(lignes)


# ---------------- 7. PROGRAMME PRINCIPAL ----------------
def mettre_a_jour_traces(traces, choix):
    for cote, p in choix.items():
        if p is not None:
            traces[cote].append(p["pieds_px"])
            traces[cote][:] = traces[cote][-NB_TRACE:] if NB_TRACE > 0 else []


def main(chemin_video, chemin_csv=None, chemin_video_out=None,
         chemin_court=FICHIER_COURT, annoter=True):
    """annoter=False : n'écrit que le CSV (beaucoup plus rapide, la vidéo annotée est sautée)."""
    base = os.path.splitext(os.path.basename(chemin_video))[0]
    chemin_csv = chemin_csv or os.path.join(DOSSIER_SORTIE, f"{base}_joueurs.csv")
    chemin_video_out = chemin_video_out or os.path.join(DOSSIER_SORTIE, f"{base}_annote.mp4")

    court = Court.load(chemin_court)
    modele = charger_modele()

    # ---- Passe 1 : détection YOLO + identité A/B ----
    video = ouvrir_video(chemin_video)
    fps_video = video.get(cv2.CAP_PROP_FPS) or 25.0
    dt_s = PAS / fps_video
    profils = {"A": None, "B": None}
    frames_sans_match = 0
    suivi = {}

    numero = 0
    while MAX_IMAGES is None or numero < MAX_IMAGES:
        ok, image = video.read()
        if not ok:
            break
        if numero % PAS == 0:
            personnes = detecter_personnes(modele, image, court)
            choix, profils = identifier_joueurs_ab(court, personnes, profils, dt_s)
            if choix.get("A") is None and choix.get("B") is None:
                frames_sans_match += 1
                if frames_sans_match > 300:
                    profils = {"A": None, "B": None}
                    frames_sans_match = 0
            else:
                frames_sans_match = 0
            suivi[numero] = {ident: (dict(p, source="yolo") if p is not None else None)
                             for ident, p in choix.items()}
        if numero % 100 == 0:
            print(f"détection : image {numero}...", flush=True)
        numero += 1
    video.release()

    # ---- Interpolation des trous ----
    non_combles = interpoler_trous(suivi, court)
    for ident, f0, f1, duree in non_combles:
        print(f"Trou non comblé : joueur {ident}, images {f0} -> {f1} ({duree} images sans détection)")

    # ---- CSV ----
    lignes = []
    for f in sorted(suivi):
        for ident in ("A", "B"):
            if suivi[f][ident] is not None:
                lignes.append(creer_ligne(ident, f, suivi[f][ident]))
    ecrire_csv(lignes, chemin_csv)
    nb = {s: sum(1 for l in lignes if l["source"] == s) for s in ("yolo", "interp", "interp_long")}
    print(f"{len(lignes)} lignes écrites dans {chemin_csv} "
          f"(détectées : {nb['yolo']}, interpolées : {nb['interp']}, interpolées longues : {nb['interp_long']})",
          flush=True)

    if not annoter:
        print("Vidéo annotée ignorée (annoter=False)")
        return

    # ---- Passe 2 : vidéo annotée ----
    video = ouvrir_video(chemin_video)
    ecrivain = creer_ecrivain(video, chemin_video_out)
    traces = {"A": [], "B": []}
    choix = {"A": None, "B": None}
    numero = 0
    while MAX_IMAGES is None or numero < MAX_IMAGES:
        ok, image = video.read()
        if not ok:
            break
        if numero in suivi:
            choix = suivi[numero]
            mettre_a_jour_traces(traces, choix)
        ecrivain.write(annoter_image(image, court, choix, traces, numero))
        if numero % 100 == 0:
            print(f"vidéo annotée : image {numero}...")
        numero += 1
    video.release()
    ecrivain.release()
    print(f"Vidéo annotée : {chemin_video_out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage : python detect_joueur.py video.mp4 [joueurs.csv] [video_annotee.mp4] [court.json]")
    main(sys.argv[1],
         sys.argv[2] if len(sys.argv) > 2 else None,
         sys.argv[3] if len(sys.argv) > 3 else None,
         sys.argv[4] if len(sys.argv) > 4 else FICHIER_COURT)