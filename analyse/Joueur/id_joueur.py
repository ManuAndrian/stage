"""identite_joueurs.py — qui est qui APRÈS un changement de camp ? (reconnaissance par apparence)

Les noms « A » / « B » du suivi sont des noms de POSITION (A = proche, B = lointain) : ils ne
suivent pas la personne. Ce module reconnaît les deux PERSONNES à leur tenue (haut + bas du corps)
et dit, à n'importe quelle image, quelle personne est au proche et laquelle est au lointain.

Personnes : "A" = la personne qui est au PROCHE au début de la calibration (`proche_initial`="A"),
"B" = l'autre. Si votre clip commence après un changement de camp : proche_initial="B".

PRINCIPE
  1. Calibration : sur les premières secondes (identité connue : le proche = proche_initial), on
     calcule un profil de couleur par personne (histogrammes torse + jambes, peau masquée).
  2. Analyse : toutes les `pas_s` secondes, on regarde les DEUX joueurs ensemble et on compare les deux
     affectations possibles (proche=A, lointain=B) contre (proche=B, lointain=A). Score s dans [-1, 1] :
     > 0 = pas d'échange, < 0 = échange. Comparer les deux ensemble est bien plus sûr que juger chacun.
  3. mapping(image) : médiane des scores sur ±fenetre_s secondes. On s'ABSTIENT (None) si la confiance
     est faible, si les échantillons se contredisent, ou si les deux tenues sont trop proches.

Dépendances : numpy, pandas, opencv-python. Le CSV joueurs doit avoir : frame_csv, x1, y1, x2, y2, y_m, source.

Usage :
    ident = IdentiteJoueurs.depuis_video("match.mp4", df_joueurs, proche_initial="A", fps=30)
    ident.sauver("identite.json")                 # évite de relire la vidéo
    ident.mapping(5000)  -> {"proche": "B", "lointain": "A", "confiance": 0.61}  ou  None
    python identite_joueurs.py --video match.mp4 --joueurs match_joueurs.csv --fps 30
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd

Y_M_PROCHE_MIN = 13.0       # mêmes bornes que f_joueur.py
Y_M_LOINTAIN_MAX = 10.5
H_MIN_PX = 40               # boîte trop petite : couleurs inexploitables
BORD_PX = 3                 # boîte collée au bord de l'image : tronquée, ignorée
SEP_MIN = 0.12              # distance mini entre les deux profils, sinon identification non fiable
SEUIL_CONFIANCE = 0.10
ACCORD_MIN = 0.70
N_ZONES, N_BINS = 2, 16     # torse, jambes ; 4 classes achromatiques + 12 teintes


def _autre(p):
    return "B" if p == "A" else "A"


# ===================================================================================== descripteur
def _hist_zone(zone, masquer_peau=True):
    """Histogramme (16,) d'une zone BGR : 4 niveaux pour blanc/gris/noir + 12 teintes. None si trop petit."""
    if zone.size == 0:
        return None
    hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    achro = (s < 45) | (v < 50)
    garde = np.ones(len(h), bool)
    if masquer_peau:
        garde &= ~((~achro) & (h >= 3) & (h <= 22) & (s >= 40) & (s <= 170) & (v >= 70))
    out = np.zeros(N_BINS)
    va = v[achro & garde]
    out[:4] = np.bincount(np.digitize(va, [50, 110, 180]), minlength=4)
    hc = h[(~achro) & garde]
    out[4:] = np.bincount(((hc + 7) % 180) // 15, minlength=12)      # décalage : le rouge n'est pas coupé en deux
    tot = out.sum()
    return out / tot if tot >= 20 else None


def descripteur(img, boite, masquer_peau=True):
    """(2, 16) : torse et jambes (lignes None -> NaN). img BGR, boite = (x1, y1, x2, y2)."""
    H_img, W_img = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in boite]
    h, w = y2 - y1, x2 - x1
    if h < H_MIN_PX or w < 8:
        return None
    zones = [(0.18, 0.52), (0.55, 0.88)]
    d = np.full((N_ZONES, N_BINS), np.nan)
    for k, (a, b) in enumerate(zones):
        ya, yb = int(max(0, y1 + a * h)), int(min(H_img, y1 + b * h))
        xa, xb = int(max(0, x1 + 0.2 * w)), int(min(W_img, x1 + 0.8 * w))
        hz = _hist_zone(img[ya:yb, xa:xb], masquer_peau)
        if hz is not None:
            d[k] = hz
    return d if not np.isnan(d).all() else None


def distance(d1, d2):
    """Distance de Hellinger moyenne sur les zones disponibles, dans [0, 1]."""
    ds = []
    for k in range(N_ZONES):
        if np.isnan(d1[k]).any() or np.isnan(d2[k]).any():
            continue
        bc = np.sum(np.sqrt(d1[k] * d2[k]))
        ds.append(np.sqrt(max(0.0, 1.0 - bc)))
    return float(np.mean(ds)) if ds else np.nan


def _mediane(descs):
    m = np.nanmedian(np.stack(descs), axis=0)
    for k in range(N_ZONES):
        s = np.nansum(m[k])
        if s > 0:
            m[k] = m[k] / s
    return m


# ===================================================================================== boîtes / vidéo
def _boites_par_image(df, largeur, hauteur):
    """{image: {"proche": boite, "lointain": boite}} : détections YOLO réelles uniquement, un joueur par côté,
    boîtes séparées, non tronquées."""
    out = {}
    d = df[df["source"].astype(str).str.startswith("yolo")] if "source" in df.columns else df
    for f, g in d.groupby("frame_csv"):
        pro, loin = g[g["y_m"] > Y_M_PROCHE_MIN], g[g["y_m"] < Y_M_LOINTAIN_MAX]
        if len(pro) != 1 or len(loin) != 1:
            continue
        b = {}
        for nom, r in (("proche", pro.iloc[0]), ("lointain", loin.iloc[0])):
            x1, y1, x2, y2 = float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])
            if x1 <= BORD_PX or y1 <= BORD_PX or x2 >= largeur - BORD_PX or y2 >= hauteur - BORD_PX:
                continue
            b[nom] = (x1, y1, x2, y2)
        if len(b) == 2:
            ix = max(0.0, min(b["proche"][2], b["lointain"][2]) - max(b["proche"][0], b["lointain"][0]))
            iy = max(0.0, min(b["proche"][3], b["lointain"][3]) - max(b["proche"][1], b["lointain"][1]))
            if ix * iy == 0:
                out[int(f)] = b
    return out


def _lire(video, images):
    """Génère (image, frame BGR) pour une liste CROISSANTE d'images, sans relire tout le fichier."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"vidéo illisible : {video}")
    pos = 0
    try:
        for f in images:
            while pos < f:
                if not cap.grab():
                    return
                pos += 1
            ok, img = cap.read()
            pos += 1
            if not ok:
                return
            yield f, img
    finally:
        cap.release()


def _taille_video(video):
    cap = cv2.VideoCapture(str(video))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return int(w), int(h)


def _espacer(frames, pas):
    sel, dernier = [], None
    for f in sorted(frames):
        if dernier is None or f - dernier >= pas:
            sel.append(f)
            dernier = f
    return sel


# ===================================================================================== identité
class IdentiteJoueurs:
    def __init__(self, proche_initial="A", fps=30.0):
        self.proche_initial = proche_initial
        self.fps = float(fps)
        self.profils = {}                 # {"A": (2,16), "B": (2,16)}
        self.separation = None
        self.bruit = None
        self.images = np.array([], int)   # images échantillonnées
        self.scores = np.array([], float)  # s dans [-1, 1]
        self.avertissements = []

    # ---------------------------------------------------------------- calibration
    def calibrer(self, video, df_joueurs, calib=None, pas_s=0.5, max_par_personne=60):
        w, h = _taille_video(video)
        boites = _boites_par_image(df_joueurs, w, h)
        if not boites:
            raise ValueError("aucune image exploitable (un joueur par côté, boîtes non tronquées) pour calibrer")
        f0 = min(boites) if calib is None else int(calib[0])
        f1 = f0 + int(20 * self.fps) if calib is None else int(calib[1])
        cand = _espacer([f for f in boites if f0 <= f <= f1], max(1, int(pas_s * self.fps)))
        pro, loin = self.proche_initial, _autre(self.proche_initial)
        recoltes = {pro: [], loin: []}
        for f, img in _lire(video, cand):
            for cote, personne in (("proche", pro), ("lointain", loin)):
                d = descripteur(img, boites[f][cote])
                if d is not None and len(recoltes[personne]) < max_par_personne:
                    recoltes[personne].append(d)
        for p, ds in recoltes.items():
            if len(ds) < 5:
                raise ValueError(f"calibration insuffisante pour la personne {p} ({len(ds)} échantillons)")
            self.profils[p] = _mediane(ds)
        self.separation = distance(self.profils["A"], self.profils["B"])
        self.bruit = float(np.nanmedian([distance(d, self.profils[p]) for p, ds in recoltes.items() for d in ds]))
        if not (self.separation >= SEP_MIN):
            self.avertissements.append(
                f"tenues trop proches (distance {self.separation:.2f} < {SEP_MIN}) : identification non fiable")
        elif self.separation < 2.5 * self.bruit:
            self.avertissements.append(
                f"profils peu séparés (distance {self.separation:.2f} pour un bruit de {self.bruit:.2f})")
        return self

    # ---------------------------------------------------------------- analyse
    def analyser(self, video, df_joueurs, debut=None, fin=None, pas_s=1.0):
        if not self.profils:
            raise RuntimeError("calibrer() d'abord")
        w, h = _taille_video(video)
        boites = _boites_par_image(df_joueurs, w, h)
        cand = [f for f in boites if (debut is None or f >= debut) and (fin is None or f <= fin)]
        cand = _espacer(cand, max(1, int(pas_s * self.fps)))
        pro, loin = self.proche_initial, _autre(self.proche_initial)
        imgs, sc = [], []
        for f, img in _lire(video, cand):
            c_same = c_swap = 0.0
            n = 0
            # « pas d'échange » : le proche est encore la personne `pro`, le lointain la personne `loin`
            for cote, ref_same, ref_swap in (("proche", self.profils[pro], self.profils[loin]),
                                             ("lointain", self.profils[loin], self.profils[pro])):
                d = descripteur(img, boites[f][cote])
                if d is None:
                    continue
                a, b = distance(d, ref_same), distance(d, ref_swap)
                if np.isnan(a) or np.isnan(b):
                    continue
                c_same += a
                c_swap += b
                n += 1
            if n and (c_same + c_swap) > 1e-9:
                imgs.append(f)
                sc.append((c_swap - c_same) / (c_same + c_swap))
        self.images = np.array(imgs, int)
        self.scores = np.array(sc, float)
        return self

    @classmethod
    def depuis_video(cls, video, df_joueurs, proche_initial="A", fps=30.0, calib=None, pas_s=1.0):
        o = cls(proche_initial, fps)
        o.calibrer(video, df_joueurs, calib=calib)
        o.analyser(video, df_joueurs, pas_s=pas_s)
        return o

    # ---------------------------------------------------------------- requête
    def mapping(self, image, fenetre_s=6.0, seuil=SEUIL_CONFIANCE, accord_min=ACCORD_MIN, min_echantillons=4):
        """{"proche": "A"|"B", "lointain": ..., "confiance": float} ou None (abstention)."""
        if self.separation is None or not (self.separation >= SEP_MIN) or len(self.images) == 0:
            return None
        w = int(fenetre_s * self.fps)
        m = (self.images >= image - w) & (self.images <= image + w)
        if m.sum() < min_echantillons:
            return None
        s = self.scores[m]
        med = float(np.median(s))
        accord = float(np.mean(np.sign(s) == np.sign(med))) if med != 0 else 0.0
        conf = abs(med) * accord
        if conf < seuil or accord < accord_min:
            return None
        echange = med < 0
        proche = _autre(self.proche_initial) if echange else self.proche_initial
        return {"proche": proche, "lointain": _autre(proche), "confiance": round(conf, 3)}

    def segments(self, fenetre_s=6.0):
        """Liste de (image_debut, image_fin, proche|None, confiance) par plages homogènes (pas de 1 échantillon)."""
        out = []
        for f in self.images:
            m = self.mapping(int(f), fenetre_s)
            cle = None if m is None else m["proche"]
            if out and out[-1][2] == cle:
                out[-1][1] = int(f)
                out[-1][3] = max(out[-1][3], 0.0 if m is None else m["confiance"])
            else:
                out.append([int(f), int(f), cle, 0.0 if m is None else m["confiance"]])
        return [tuple(x) for x in out]

    # ---------------------------------------------------------------- sauvegarde
    def sauver(self, chemin):
        with open(chemin, "w") as fh:
            json.dump({"proche_initial": self.proche_initial, "fps": self.fps,
                       "profils": {k: np.nan_to_num(v, nan=-1).tolist() for k, v in self.profils.items()},
                       "separation": self.separation, "bruit": self.bruit,
                       "images": self.images.tolist(), "scores": self.scores.tolist(),
                       "avertissements": self.avertissements}, fh)

    @classmethod
    def charger(cls, chemin):
        with open(chemin) as fh:
            d = json.load(fh)
        o = cls(d["proche_initial"], d["fps"])
        o.profils = {k: np.where(np.array(v) < 0, np.nan, np.array(v)) for k, v in d["profils"].items()}
        o.separation, o.bruit = d["separation"], d["bruit"]
        o.images, o.scores = np.array(d["images"], int), np.array(d["scores"], float)
        o.avertissements = d.get("avertissements", [])
        return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--joueurs", required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--proche-initial", default="A", choices=["A", "B"])
    ap.add_argument("--sortie", default=None, help="fichier .json où sauver l'identité")
    a = ap.parse_args()
    o = IdentiteJoueurs.depuis_video(a.video, pd.read_csv(a.joueurs), a.proche_initial, a.fps)
    print(f"distance entre les deux profils : {o.separation:.2f} (bruit {o.bruit:.2f}) ; {len(o.images)} échantillons")
    for w in o.avertissements:
        print("ATTENTION :", w)
    for d, f, p, c in o.segments():
        print(f"  images {d:6d}-{f:6d} : proche = {p if p else 'indéterminé'}  (confiance {c:.2f})")
    if a.sortie:
        o.sauver(a.sortie)


if __name__ == "__main__":
    main()