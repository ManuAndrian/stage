"""
Annotation manuelle de la position de la balle (vérité terrain).

Pourquoi : pour savoir si la détection est bonne, il faut une référence faite
à la main. Ce script affiche la vidéo image par image ; vous cliquez sur la
balle, ou vous indiquez qu'elle n'est pas visible. Aucune détection du modèle
n'est affichée (pour ne pas vous influencer).

Touches :
  clic gauche : la balle est ICI (centre de la balle)
  n           : la balle n'est PAS visible sur cette image (cachée, hors
                champ, ou point terminé). Important : ces images servent à
                mesurer les fausses détections.
  s           : sauter l'image (non annotée, ignorée par la comparaison)
  b           : revenir à l'image précédente (pour corriger)
  q           : enregistrer et quitter (vous pouvez reprendre plus tard)

Exemple (PowerShell, depuis le dossier de la vidéo) :
  python annotate_ball.py --video video7.mp4 --start 150 --end 260 ^
      --out gt_video7.csv --roi 150,50,1100,700 --scale 1.5

Reprise : si le fichier --out existe déjà, les images déjà annotées sont
conservées et le script reprend à la première image non annotée.

Sortie : CSV  frame,x,y,visible  (coordonnées en pixels de la vidéo d'origine,
numéro de frame = même numérotation que run_video.py, qui compte depuis 0).
"""
import argparse
import csv
import os

import cv2


def load_existing(path):
    gt = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                fr = int(r["frame"])
                if int(r["visible"]) == 1:
                    gt[fr] = (float(r["x"]), float(r["y"]))
                else:
                    gt[fr] = None
    return gt


def save(path, gt):
    d = osp_dir(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "visible"])
        for fr in sorted(gt):
            p = gt[fr]
            if p is None:
                w.writerow([fr, "", "", 0])
            else:
                w.writerow([fr, f"{p[0]:.1f}", f"{p[1]:.1f}", 1])


def osp_dir(path):
    return os.path.dirname(os.path.abspath(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="gt.csv")
    ap.add_argument("--start", type=int, default=0, help="première image à annoter")
    ap.add_argument("--end", type=int, default=-1, help="dernière image (-1 = fin)")
    ap.add_argument("--step", type=int, default=1,
                    help="1 = toutes les images (recommandé : la balle est plus facile à suivre)")
    ap.add_argument("--roi", default=None,
                    help="x0,y0,x1,y1 : n'afficher que cette zone (agrandie), ex. le court")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="agrandissement de l'affichage (1.5 ou 2 si la balle est trop petite)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir {args.video}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = total - 1 if args.end < 0 else min(args.end, total - 1)
    frames = list(range(args.start, end + 1, args.step))

    if args.roi:
        x0, y0, x1, y1 = [int(v) for v in args.roi.split(",")]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    sc = args.scale

    gt = load_existing(args.out)
    idx = 0
    while idx < len(frames) and frames[idx] in gt:
        idx += 1
    if idx >= len(frames):
        print("Toutes les images de cette plage sont déjà annotées.")
        return

    state = {"click": None}

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (mx / sc + x0, my / sc + y0)

    win = "Annotation balle"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    last_read = [None]

    def get_frame(f):
        """Lit l'image f (lecture continue si possible, sinon repositionnement)."""
        if last_read[0] is None or f != last_read[0] + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        last_read[0] = f if ok else None
        return img if ok else None

    def to_disp(x, y):
        return int(round((x - x0) * sc)), int(round((y - y0) * sc))

    n_since_save = 0
    while 0 <= idx < len(frames):
        f = frames[idx]
        img = get_frame(f)
        if img is None:
            print(f"Lecture impossible de l'image {f}, arrêt.")
            break
        base = cv2.resize(img[y0:y1, x0:x1], None, fx=sc, fy=sc,
                          interpolation=cv2.INTER_LINEAR)
        state["click"] = None
        action = None
        while action is None:
            disp = base.copy()
            # repère discret : position annotée à l'image précédente (aide à retrouver la balle)
            prev_f = f - args.step
            if prev_f in gt and gt[prev_f] is not None:
                px, py = to_disp(*gt[prev_f])
                cv2.drawMarker(disp, (px, py), (180, 180, 180), cv2.MARKER_CROSS, 14, 1)
            # annotation déjà enregistrée pour cette image (cas d'un retour en arrière)
            if f in gt and gt[f] is not None:
                cx, cy = to_disp(*gt[f])
                cv2.circle(disp, (cx, cy), 9, (0, 0, 255), 1)
            status = "non annotee"
            if f in gt:
                status = "balle absente" if gt[f] is None else "annotee"
            cv2.putText(disp, f"frame {f} ({idx + 1}/{len(frames)}) [{status}]", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(disp, "clic=balle  n=absente  s=sauter  b=retour  q=quitter",
                        (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
            cv2.imshow(win, disp)
            k = cv2.waitKey(20) & 0xFF
            if state["click"] is not None:
                gt[f] = state["click"]
                action = "next"
            elif k == ord("n"):
                gt[f] = None
                action = "next"
            elif k == ord("s"):
                action = "next"
            elif k == ord("b"):
                action = "back"
            elif k == ord("q"):
                action = "quit"
        if action == "quit":
            break
        idx = idx + 1 if action == "next" else max(0, idx - 1)
        n_since_save += 1
        if n_since_save >= 10:
            save(args.out, gt)
            n_since_save = 0

    cap.release()
    cv2.destroyAllWindows()
    save(args.out, gt)
    n_vis = sum(1 for v in gt.values() if v is not None)
    print(f"Enregistré : {args.out} | {len(gt)} images annotées, "
          f"dont {n_vis} avec balle visible et {len(gt) - n_vis} sans balle.")


if __name__ == "__main__":
    main()