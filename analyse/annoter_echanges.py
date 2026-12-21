"""annoter_echanges.py — vidéo annotée des échanges détectés par separation.py.

Rejoue la pipeline complète (filtrage balle -> detecter_rebonds -> separer avec
validation par les boîtes joueurs -> fusion services) puis dessine image par image :
  - boîtes des joueurs (CSV joueurs, nearest frame) ;
  - position de la balle ;
  - chaque événement pendant ~0,5 s après son image : type, côté, joueur, faute.

Usage (PowerShell, depuis WASB-SBDT) :
  python analyse/annoter_echanges.py --video video_test/echange.mp4 \
      --csv test_lo/echange_ball.csv --fps 30 --players-csv test_lo/echange_joueurs.csv \
      --out test_lo/echange_echanges.mp4
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
ANALYSE = Path(__file__).resolve().parent
for _p in (str(RACINE), str(ANALYSE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chemins  # noqa: F401  (ajoute models/, la racine et les sous-dossiers à sys.path)

try:
    from .separation import (Balle, charger_court, filtrer_balles,
                             charger_homographie_court, separer,
                             resolution_auto, Court, MARGE_M)
    from .fusion import analyser_avec_services
    from .match import points_depuis_classes
except ImportError:
    from separation import (Balle, charger_court, filtrer_balles,
                            charger_homographie_court, separer,
                            resolution_auto, Court, MARGE_M)
    from fusion import analyser_avec_services
    from match import points_depuis_classes

# BGR
COULEURS_TYPE = {
    "frappe": (60, 220, 60),          # vert
    "frappe_en_air": (60, 220, 220),  # jaune
    "rebond": (255, 160, 60),         # bleu clair
    "incertain": (60, 165, 255),      # orange
    "service": (255, 0, 255),         # magenta
}
COULEUR_JOUEUR = {"A": (0, 200, 0), "B": (0, 140, 255)}
DUREE_AFFICHAGE_EVT = 0.5    # secondes pendant lesquelles l'étiquette reste affichée
LIGNES_PANNEAU = 9           # événements visibles dans le panneau latéral


def _nearest(rows, frame):
    """Ligne de `rows` (DataFrame trié par frame_csv) la plus proche de `frame`."""
    if rows is None or len(rows) == 0:
        return None
    idx = rows["frame_csv"].to_numpy()
    k = int(np.abs(idx - frame).argmin())
    return rows.iloc[k] if abs(int(idx[k]) - frame) <= 4 else None


def analyser(args):
    """Renvoie (classes, df_ball_vis, df_joueurs) — même pipeline que separation.main."""
    df_raw = pd.read_csv(args.csv)
    df_raw = filtrer_balles(df_raw, H_px2m=charger_homographie_court(args.court),
                            v_max_px=args.v_max, max_trou_interp=15)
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
    points, _ = points_depuis_classes(classes, fps=args.fps)
    return classes, vis, df_joueurs, points


VERDICTS = {"dedans": "D", "dehors": "DEHORS", "limite": "limite"}


def dessiner_ecran(frame, numero, classes, vis, df_joueurs, fps, points):
    """Dessine tout sur `frame` (modifiée sur place)."""
    h, w = frame.shape[:2]

    # --- joueurs ---
    if df_joueurs is not None:
        for nom, g in df_joueurs.groupby("joueur"):
            g = g.sort_values("frame_csv")
            r = _nearest(g, numero)
            if r is None:
                continue
            x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
            coul = COULEUR_JOUEUR.get(nom, (200, 200, 200))
            cv2.rectangle(frame, (x1, y1), (x2, y2), coul, 2)
            cv2.putText(frame, nom, (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, coul, 2)

    # --- balle ---
    fr = vis["frame"].to_numpy()
    k = int(np.abs(fr - numero).argmin()) if len(fr) else -1
    bx = by = None
    if k >= 0 and abs(int(fr[k]) - numero) <= 3:
        bx, by = float(vis["x"].iloc[k]), float(vis["y"].iloc[k])
        cv2.circle(frame, (int(bx), int(by)), 7, (0, 255, 255), -1)
        cv2.circle(frame, (int(bx), int(by)), 10, (0, 255, 255), 1)

    # --- événement le plus proche dans le temps (étiquette près de la balle) ---
    if classes:
        evt = min(classes, key=lambda c: abs(float(c["image"]) - numero))
        if abs(float(evt["image"]) - numero) <= DUREE_AFFICHAGE_EVT * fps and bx is not None:
            coul = COULEURS_TYPE.get(evt["type"], (255, 255, 255))
            tag = evt["type"].upper()
            if evt.get("joueur"):
                tag += f" {evt['joueur']}"
            cv2.putText(frame, tag, (int(bx) + 14, int(by) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, coul, 2)
            if evt.get("faute_point"):
                cv2.putText(frame, "FAUTE", (int(bx) + 14, int(by) + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            verdict = (evt.get("terrain") or {}).get("verdict")
            if verdict == "dehors":
                cv2.putText(frame, "DEHORS", (int(bx) + 14, int(by) + 36 if evt.get("faute_point") else int(by) + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # --- point gagné (issue de points_depuis_classes : match.py) ---
    if points:
        pt = min(points, key=lambda p: abs(float(p["image"]) - numero))
        if abs(float(pt["image"]) - numero) <= DUREE_AFFICHAGE_EVT * fps:
            msg = f"+1 {pt['gagnant']}  ({pt['raison']})"
            cv2.putText(frame, msg, (w // 2 - 160, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # --- panneau : derniers événements ---
    passes = [c for c in classes if float(c["image"]) <= numero]
    passes = passes[-LIGNES_PANNEAU:]
    y0 = 60
    for c in passes:
        coul = COULEURS_TYPE.get(c["type"], (255, 255, 255))
        t_s = float(c["image"]) / fps
        txt = f"{t_s:5.1f}s {c['cote'][:1]} {c['type'][:9]:<9}"
        if c.get("joueur"):
            txt += f" {c['joueur']}"
        verdict = (c.get("terrain") or {}).get("verdict")
        if verdict:
            txt += f" {VERDICTS.get(verdict, verdict)}"
        if c.get("faute_point"):
            txt += " FAUTE"
        elif c.get("source") == "service" and c.get("point_gagnant"):
            txt += f" +1 {c['point_gagnant']}"
        cv2.putText(frame, txt, (w - 320, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, coul, 1)
        y0 += 22
    cv2.putText(frame, f"image {numero}  ({numero / fps:.1f} s)", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame


def main():
    ap = argparse.ArgumentParser(description="Vidéo annotée des échanges (separation + joueurs)")
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--csv", "--ball-csv", dest="csv", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--players-csv", type=Path, default=None)
    ap.add_argument("--court", type=Path, default=None)
    ap.add_argument("--cache", type=int, default=10)
    ap.add_argument("--y-split", type=float, default=520.0)
    ap.add_argument("--double", action="store_true", help="limites du double")
    ap.add_argument("--marge", type=float, default=MARGE_M)
    ap.add_argument("--v-max", type=float, default=140.0,
                    help="vitesse max de suivi balle en px/image (défaut 140 ; 250 pour les CSV du tracker impact)")
    ap.add_argument("--out", type=Path, default=Path("echanges_annote.mp4"))
    args = ap.parse_args()

    classes, vis, df_joueurs, points = analyser(args)
    print(f"{len(classes)} événements analysés, {len(points)} points -> {args.out}")
    for p in points:
        print(f"  point img {p['image']:7.1f} : +1 {p['gagnant']} ({p['source']} : {p['raison']})")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"Impossible de lire {args.video}")
    fps_video = cap.get(cv2.CAP_PROP_FPS) or args.fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps_video, (w, h))

    numero = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dessiner_ecran(frame, numero, classes, vis, df_joueurs, args.fps, points)
        out.write(frame)
        numero += 1
        if numero % 200 == 0:
            print(f"image {numero}...")
    cap.release()
    out.release()
    print(f"Terminé : {args.out} ({numero} images)")


if __name__ == "__main__":
    main()
