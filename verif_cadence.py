"""
Mesure la cadence RÉELLE d'une vidéo : combien d'images sont des copies de la
précédente (typique d'une vidéo 30 fps étirée à 50 fps).

Usage (PowerShell) :
  python verif_cadence.py video7.mp4
  python verif_cadence.py video7.mp4 --debut 200 --n 600

Lecture du résultat :
  ~0 % d'images répétées            -> vraie cadence = cadence affichée, rien à corriger
  ~40 % répétées, écarts 2,3,2,3    -> source à 30 fps dans un fichier à 50 fps
  ~50 % répétées, écarts 2,2,2,2    -> source à 25 fps dans un fichier à 50 fps
Pour qu'une mesure soit fiable, choisissez une partie où ça bouge (échange en cours).
"""
import argparse
from collections import Counter

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--debut", type=int, default=0)
    ap.add_argument("--n", type=int, default=600, help="nombre d'images analysées")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit("Impossible d'ouvrir la vidéo.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.debut)

    diffs, prev = [], None
    while len(diffs) < args.n:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (480, 270)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            diffs.append(float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    d = np.array(diffs)
    if len(d) < 30:
        raise SystemExit("Trop peu d'images lues.")

    # une image est "répétée" si son écart avec la précédente est très inférieur à
    # l'écart typique des images voisines (on ignore les passages sans mouvement)
    # référence = mouvement "typique" du voisinage, pris sur le 75e centile (et non la
    # médiane : si la moitié des images sont des copies, la médiane serait presque nulle)
    med = np.array([np.percentile(d[max(0, i - 5):i + 6], 75) for i in range(len(d))])
    actif = med > 0.8
    rep = (d < 0.25 * med) & actif
    n_act = int(actif.sum())
    if n_act < 20:
        raise SystemExit("Presque aucun mouvement dans cet extrait : essayez --debut sur un échange.")
    frac = rep.sum() / n_act
    idx = np.where(rep)[0]
    ecarts = np.diff(idx)

    print(f"Cadence affichée : {fps:.1f} fps | images analysées : {len(d)} (dont {n_act} avec mouvement)")
    print(f"Images répétées : {int(rep.sum())} soit {100 * frac:.0f} % des images en mouvement")
    if len(ecarts):
        top = Counter(ecarts.tolist()).most_common(4)
        print("Écarts les plus fréquents entre deux répétitions :",
              ", ".join(f"{e} (x{c})" for e, c in top))
    print(f"Cadence réelle estimée : {fps * (1 - frac):.1f} fps")
    if frac < 0.08:
        print("-> Pas de duplication notable : la cadence affichée est la bonne.")
    else:
        print("-> Des images sont dupliquées : voir la correction avec mpdecimate ou un export "
              "à la cadence réelle.")


if __name__ == "__main__":
    main()