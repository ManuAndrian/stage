"""
Exporte des zooms des images où la balle est probablement MANQUÉE.

Principe : dans le CSV produit par run_video.py, on cherche les "trous" (images
sans détection) situés entre deux détections proches l'une de l'autre. La balle
y est très probablement présente. On estime sa position par interpolation et on
sauvegarde un zoom de la vidéo à cet endroit, SANS rien dessiner dessus.

IMPORTANT : donnez la vidéo ORIGINALE (pas la vidéo _overlay.mp4), sinon la
traînée jaune dessinée par le script masque la balle.

Exemple (PowerShell) :
  python export_missed.py --video video7.mp4 --csv essai_loin\\video7_ball.csv ^
      --out manquees --ymin 400 --n 20

Sorties dans <out> :
  planche.jpg      -> toutes les vignettes sur une seule image (à regarder en premier)
  frame_XXXX.jpg   -> une vignette agrandie par image
  manquees.csv     -> à remplir : balle_visible (oui/non) et situation
Les petits traits sur les bords de chaque vignette se croisent à la position
estimée de la balle : regardez autour de ce point.
"""
import argparse
import csv
import math 
import os
import os.path as osp

import cv2
import numpy as np


def read_csv(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            fr = int(r["frame"])
            if r["visible"] == "1":
                rows[fr] = (float(r["x"]), float(r["y"]))
            else:
                rows[fr] = None
    return rows


def find_gaps(rows, max_gap, max_speed):
    """Retourne {frame: (x_est, y_est)} pour les images sans détection situées
    dans un trou court entre deux détections cohérentes."""
    frames = sorted(rows)
    est = {}
    i = 0
    while i < len(frames):
        f = frames[i]
        if rows[f] is None:
            j = i
            while j < len(frames) and rows[frames[j]] is None:
                j += 1
            gap = j - i
            if i > 0 and j < len(frames) and gap <= max_gap:
                a, b = frames[i - 1], frames[j]
                pa, pb = rows[a], rows[b]
                if pa is not None and pb is not None and b - a == gap + 1:
                    if math.dist(pa, pb) <= max_speed * (gap + 1):
                        for k in range(i, j):
                            t = (frames[k] - a) / float(b - a)
                            est[frames[k]] = (pa[0] + t * (pb[0] - pa[0]),
                                              pa[1] + t * (pb[1] - pa[1]))
            i = j
        else:
            i += 1
    return est


def pick_evenly(items, n):
    if len(items) <= n:
        return items
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[k] for k in sorted(set(idx.tolist()))]


def make_tile(frame, cx, cy, half_w, half_h, zoom, label):
    H, W = frame.shape[:2]
    x0 = int(round(min(max(cx - half_w, 0), W - 2 * half_w)))
    y0 = int(round(min(max(cy - half_h, 0), H - 2 * half_h)))
    crop = frame[y0:y0 + 2 * half_h, x0:x0 + 2 * half_w].copy()
    crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    # traits repères sur les bords, qui se croisent sur la position estimée
    px = int(round((cx - x0) * zoom))
    py = int(round((cy - y0) * zoom))
    h, w = crop.shape[:2]
    for (a, b) in [((px, 0), (px, 10)), ((px, h - 11), (px, h - 1)),
                   ((0, py), (10, py)), ((w - 11, py), (w - 1, py))]:
        cv2.line(crop, a, b, (255, 255, 255), 2)
        cv2.line(crop, a, b, (0, 0, 0), 1)
    bar = np.full((24, w, 3), 30, np.uint8)
    cv2.putText(bar, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return np.vstack([bar, crop])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="vidéo ORIGINALE")
    ap.add_argument("--csv", required=True, help="CSV de run_video.py")
    ap.add_argument("--out", default="manquees")
    ap.add_argument("--n", type=int, default=20, help="nombre d'images exportées")
    ap.add_argument("--max-gap", type=int, default=8, help="trou maximal (en images)")
    ap.add_argument("--max-speed", type=float, default=80.0,
                    help="déplacement max de la balle par image (px)")
    ap.add_argument("--ymin", type=float, default=None,
                    help="garde seulement y >= ymin (ex. 400 = côté proche)")
    ap.add_argument("--ymax", type=float, default=None,
                    help="garde seulement y <= ymax (ex. 400 = côté lointain)")
    ap.add_argument("--half-w", type=int, default=80)
    ap.add_argument("--half-h", type=int, default=60)
    ap.add_argument("--zoom", type=int, default=4)
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()

    rows = read_csv(args.csv)
    est = find_gaps(rows, args.max_gap, args.max_speed)
    cand = sorted(f for f, (x, y) in est.items()
                  if (args.ymin is None or y >= args.ymin)
                  and (args.ymax is None or y <= args.ymax))
    print(f"{len(est)} images manquées probables, {len(cand)} dans la zone demandée")
    if not cand:
        raise SystemExit("Rien à exporter : essayez --max-gap plus grand ou sans --ymin/--ymax")
    chosen = pick_evenly(cand, args.n)
    wanted = set(chosen)

    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir {args.video}")
    first = min(chosen)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    idx = first
    tiles = {}
    while idx <= max(chosen):
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            cx, cy = est[idx]
            tile = make_tile(frame, cx, cy, args.half_w, args.half_h, args.zoom,
                             f"image {idx}  pos~({cx:.0f},{cy:.0f})")
            cv2.imwrite(osp.join(args.out, f"frame_{idx:05d}.jpg"), tile)
            tiles[idx] = cv2.resize(tile, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        idx += 1
    cap.release()

    ordered = [tiles[f] for f in chosen if f in tiles]
    th, tw = ordered[0].shape[:2]
    rws = []
    for r in range(0, len(ordered), args.cols):
        line = ordered[r:r + args.cols]
        while len(line) < args.cols:
            line.append(np.zeros((th, tw, 3), np.uint8))
        rws.append(np.hstack(line))
    cv2.imwrite(osp.join(args.out, "planche.jpg"), np.vstack(rws))

    with open(osp.join(args.out, "manquees.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x_estime", "y_estime", "balle_visible", "situation"])
        for fr in chosen:
            w.writerow([fr, f"{est[fr][0]:.0f}", f"{est[fr][1]:.0f}", "", ""])
    print(f"{len(ordered)} vignettes dans {args.out}\\ (ouvrez planche.jpg)")


if __name__ == "__main__":
    main()
