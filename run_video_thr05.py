"""
Détection de balle WASB sur une vidéo (CPU ou CUDA), sans Hydra.
Version seuil 0.5 (copie de run_video.py ; le seuil se règle aussi avec --score-threshold).

Réutilise uniquement models/hrnet.py et configs/model/wasb.yaml du dépôt
nttcom/WASB-SBDT, avec le même prétraitement / post-traitement que
detectors/detector.py + detectors/postprocessor.py + trackers/online.py.

Corrections par rapport à la version précédente :
  1. make_affine : échelle = min(inp_w / w, inp_h / h), pour que --roi ne coupe
     plus le haut/bas d'une zone qui n'est pas en 16:9 (identique à l'original
     pour une image 16:9 complète).
  2. --max-disp : le déplacement maximal entre deux images est réglable
     (défaut 300 px, valeur du dépôt).

Exemple (PowerShell, depuis le dossier de ce script) :
  python run_video.py --repo C:\\chemin\\WASB-SBDT ^
      --weights C:\\chemin\\WASB-SBDT\\pretrained_weights\\wasb_tennis_best.pth.tar ^
      --video match.mp4 --out sortie --max-frames 600 --roi 200,100,1700,1000

Sorties : <out>/<nom>_ball.csv  et  <out>/<nom>_overlay.mp4
"""
import argparse
import csv
import importlib.util
import os
import os.path as osp
import time
from collections import deque

import cv2
import numpy as np
import torch
import yaml

# ---- paramètres identiques à la config d'évaluation du dépôt -----------------
SCORE_THRESHOLD = 0.5   # detector.postprocessor.score_threshold
DEFAULT_MAX_DISP = 300  # tracker.max_disp (en pixels de l'image d'origine)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class AttrDict(dict):
    """dict accessible par clés ET par attributs (comme la config Hydra du dépôt)."""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


def to_attr(o):
    if isinstance(o, dict):
        return AttrDict({k: to_attr(v) for k, v in o.items()})
    if isinstance(o, list):
        return [to_attr(v) for v in o]
    return o


def load_hrnet(repo, weights, device):
    # On charge hrnet.py directement : évite d'importer tout le paquet `models`
    spec = importlib.util.spec_from_file_location(
        "wasb_hrnet", osp.join(repo, "src", "models", "hrnet.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with open(osp.join(repo, "src", "configs", "model", "wasb.yaml")) as f:
        cfg = to_attr(yaml.safe_load(f))

    model = mod.HRNet(cfg)
    if weights:
        # weights_only=False : le checkpoint contient plus que des tenseurs.
        # À n'utiliser que sur un fichier de source fiable (ici le dépôt officiel).
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        state = ckpt["model_state_dict"]
        # Entraîné avec DataParallel -> clés préfixées par "module."
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
    else:
        print("ATTENTION : aucun poids chargé (modèle aléatoire, test technique uniquement)")
    model.to(device).eval()
    return model, cfg


def make_affine(w, h, inp_w, inp_h):
    """Mise à l'échelle uniforme de (w x h) vers (inp_w x inp_h), image centrée,
    bords noirs si besoin. Échelle = min(inp_w/w, inp_h/h) : toute la zone reste
    visible. Pour une image 16:9 vers 512x288, c'est identique à get_transform()
    du dépôt (inp_w / max(w, h))."""
    k = min(inp_w / float(w), inp_h / float(h))
    return np.array([[k, 0, inp_w / 2.0 - k * w / 2.0],
                     [0, k, inp_h / 2.0 - k * h / 2.0]], dtype=np.float32)


def preprocess(frame_bgr, M, inp_w, inp_h):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    warped = cv2.warpAffine(rgb, M, (inp_w, inp_h), flags=cv2.INTER_LINEAR)
    x = (warped.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))  # 3 x H x W


def detect_blobs(hm):
    """Équivalent de _detect_blob_concomp avec use_hm_weight=True."""
    xys, scores = [], []
    if hm.max() > SCORE_THRESHOLD:
        _, hm_th = cv2.threshold(hm, SCORE_THRESHOLD, 1, cv2.THRESH_BINARY)
        n, labels = cv2.connectedComponents(hm_th.astype(np.uint8))
        for m in range(1, n):
            ys, xs = np.where(labels == m)
            ws = hm[ys, xs]
            s = ws.sum()
            xys.append(np.array([(xs * ws).sum() / s, (ys * ws).sum() / s]))
            scores.append(float(s))
    return xys, scores


@torch.no_grad()
def run_window(model, frames_t, device):
    x = torch.cat(frames_t, dim=0).unsqueeze(0).to(device)   # 1 x 9 x H x W
    out = model(x)[0]                                        # 1 x 3 x H x W
    return torch.sigmoid(out)[0].cpu().numpy()               # 3 x H x W


def track_online(dets_per_frame, n_frames, max_disp):
    """Équivalent de OnlineTracker : ignore les candidats trop loin de la
    position précédente, garde celui de plus fort score."""
    res = []
    prev = None
    for f in range(n_frames):
        dets = dets_per_frame.get(f, [])
        if prev is not None:
            dets = [d for d in dets if np.linalg.norm(d["xy"] - prev) < max_disp]
        if dets:
            best = max(dets, key=lambda d: d["score"])
            prev = best["xy"]
            res.append((best["xy"][0], best["xy"][1], 1, best["score"]))
        else:
            prev = None
            res.append((np.nan, np.nan, 0, 0.0))
    return res


def main():
    global SCORE_THRESHOLD
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="dossier racine de WASB-SBDT")
    ap.add_argument("--weights", default=None, help="wasb_tennis_best.pth.tar")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--step", type=int, default=3, choices=[1, 3],
                    help="3 = fenêtres sans recouvrement (rapide, défaut du dépôt) ; "
                         "1 = recouvrement (3x plus lent, parfois meilleur)")
    ap.add_argument("--roi", default=None,
                    help="x0,y0,x1,y1 : zone à analyser (ex. le court) en pixels vidéo")
    ap.add_argument("--inp-width", type=int, default=None,
                    help="largeur d'entrée du réseau (défaut: 512, valeur d'entraînement ; "
                         "à tester, plus grand n'est pas forcément meilleur)")
    ap.add_argument("--score-threshold", type=float, default=0.5,
                    help="seuil de la heatmap pour détecter la balle (défaut 0.5 dans ce fichier)")
    ap.add_argument("--max-disp", type=float, default=DEFAULT_MAX_DISP,
                    help="déplacement max de la balle entre 2 images, en pixels vidéo "
                         f"(défaut {DEFAULT_MAX_DISP})")
    ap.add_argument("--start", type=int, default=0, help="première frame")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = toute la vidéo")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--trail", type=int, default=12, help="longueur de la traînée")
    ap.add_argument("--court", default=None,
                    help="court.json pour filtrer les détections aberrantes "
                         "(défaut : <repo>/court.json s'il existe)")
    args = ap.parse_args()
    SCORE_THRESHOLD = args.score_threshold

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA indisponible (carte NVIDIA requise). Utilisez --device cpu.")

    device = torch.device(args.device)
    model, cfg = load_hrnet(args.repo, args.weights, device)
    inp_w, inp_h = (args.inp_width, args.inp_width * 9 // 16) if args.inp_width else (cfg["inp_width"], cfg["inp_height"])
    fin = cfg["frames_in"]  # 3

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir {args.video}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    n_target = (total - args.start) if total > 0 else 10**9
    if args.max_frames:
        n_target = min(n_target, args.max_frames)

    if args.roi:
        x0, y0, x1, y1 = [int(v) for v in args.roi.split(",")]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    cw, ch = x1 - x0, y1 - y0
    M = make_affine(cw, ch, inp_w, inp_h)
    Minv = cv2.invertAffineTransform(M)
    print(f"Vidéo {W}x{H} @ {fps:.1f} fps | zone {cw}x{ch} -> réseau {inp_w}x{inp_h} "
          f"(facteur {M[0,0]:.3f}) | device={args.device} | step={args.step} | "
          f"max_disp={args.max_disp:.0f}px | seuil={SCORE_THRESHOLD}")

    dets = {}          # frame_idx (relatif) -> liste de candidats
    buf = deque(maxlen=fin)
    last_done_end = -1
    n_read = 0
    t0 = time.time()

    def process(end_idx):
        """Traite la fenêtre [end_idx-fin+1 .. end_idx]."""
        hms = run_window(model, [b[1] for b in buf], device)
        for j in range(fin):
            f = end_idx - fin + 1 + j
            xys, scores = detect_blobs(hms[j])
            for xy, sc in zip(xys, scores):
                full = cv2.transform(xy.reshape(1, 1, 2).astype(np.float32), Minv)[0, 0]
                full = full + np.array([x0, y0], dtype=np.float32)
                dets.setdefault(f, []).append({"xy": full.astype(np.float64), "score": sc})

    while n_read < n_target:
        ok, frame = cap.read()
        if not ok:
            break
        crop = frame[y0:y1, x0:x1]
        buf.append((n_read, preprocess(crop, M, inp_w, inp_h)))
        n_read += 1
        if n_read >= fin and (n_read - fin) % args.step == 0:
            process(n_read - 1)
            last_done_end = n_read - 1
        if n_read % 100 == 0:
            el = time.time() - t0
            print(f"  {n_read} frames | {n_read/el:.1f} frames/s", flush=True)
    cap.release()
    if n_read >= fin and last_done_end < n_read - 1:
        process(n_read - 1)  # fenêtre finale (recouvrement partiel)
    el = time.time() - t0
    print(f"Détection terminée : {n_read} frames en {el:.1f}s ({n_read/max(el,1e-9):.1f} frames/s)")

    track = track_online(dets, n_read, args.max_disp)

    os.makedirs(args.out, exist_ok=True)
    base = osp.splitext(osp.basename(args.video))[0]
    csv_path = osp.join(args.out, f"{base}_ball.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "visible", "score"])
        for i, (x, y, v, s) in enumerate(track):
            w.writerow([args.start + i, "" if v == 0 else f"{x:.2f}",
                        "" if v == 0 else f"{y:.2f}", v, f"{s:.3f}"])
    n_vis = sum(t[2] for t in track)
    print(f"CSV : {csv_path}  (balle retenue sur {n_vis}/{n_read} frames, "
          f"{100*n_vis/max(n_read,1):.1f} % ; ce n'est PAS une mesure de précision)")

    # ---- filtrage des détections aberrantes (sauts tracker, balle hors terrain,
    #      micro-clusters isolés type ramasseur) ---------------------------------
    court_json = args.court or osp.join(args.repo, "court.json")
    if osp.exists(court_json):
        try:
            import sys
            sys.path.insert(0, osp.join(args.repo, "models"))
            import pandas as pd
            from filtrer_ball import charger_homographie_court, filtrer_balles
            df_csv = pd.read_csv(csv_path)
            df_csv = filtrer_balles(
                df_csv, H_px2m=charger_homographie_court(court_json), v_max_px=140.0)
            df_csv.to_csv(csv_path, index=False)
            n_vis_filtre = int((df_csv["visible"] == 1).sum())
            print(f"Filtrage : {n_vis - n_vis_filtre} détections aberrantes masquées")
        except Exception as e:
            print(f"Filtrage ignoré : {e}")

    # ---- vidéo de contrôle -----------------------------------------------------
    cap = cv2.VideoCapture(args.video)
    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    vpath = osp.join(args.out, f"{base}_overlay.mp4")
    vw = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(n_read):
        ok, frame = cap.read()
        if not ok:
            break
        if args.roi:
            cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 200, 0), 1)
        pts = [(int(track[k][0]), int(track[k][1])) for k in range(max(0, i - args.trail), i + 1)
               if track[k][2]]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(frame, a, b, (0, 255, 255), 2)
        if track[i][2]:
            cv2.circle(frame, (int(track[i][0]), int(track[i][1])), 8, (0, 0, 255), 2)
        cv2.putText(frame, f"frame {args.start + i}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        vw.write(frame)
    vw.release()
    cap.release()
    print(f"Vidéo : {vpath}")


if __name__ == "__main__":
    main()