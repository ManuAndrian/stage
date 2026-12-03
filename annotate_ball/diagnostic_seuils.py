"""
Diagnostic : le modèle WASB voit-il la balle faiblement, ou pas du tout ?

Le script passe le modèle UNE SEULE FOIS sur les images annotées à la main
(gt_*.csv de annotate_ball.py), puis répond à deux questions.

Question 1 (la plus importante) : à l'endroit exact de la vraie balle, quelle
est la valeur maximale de la heatmap du modèle ?
  - presque toujours très faible (< 0,05)  -> le modèle ne voit pas la balle
    (problème d'entrée : zone, résolution, domaine -> autre modèle / affinage)
  - souvent entre 0,05 et 0,25            -> le modèle la voit faiblement
    (un seuil plus bas + un tri par trajectoire peut récupérer beaucoup de balles)

Question 2 : pour chaque seuil (0,05 ... 0,5), quel rappel / quelle précision ?
  Deux façons de choisir parmi les candidats d'une image :
  - "meilleur score" : on garde le candidat de plus fort score (comme run_video.py)
  - "oracle"         : la vraie balle est-elle PARMI les candidats ? C'est le
    maximum qu'un tri par trajectoire pourrait espérer atteindre.

Utilisez EXACTEMENT les mêmes --roi, --inp-width, etc. que pour la détection
précédente. Les fenêtres de 3 images sont alignées comme dans run_video.py
(step=3, à partir de l'image 0).

Exemple (PowerShell, depuis le dossier WASB-SBDT) :
  python diagnostic_seuils.py --repo . ^
     --weights pretrained_weigths\\wasb_tennis_best.pth.tar ^
     --video video7.mp4 --gt annotate_ball\\gt_video7.csv ^
     --roi 120,50,1130,700 --inp-width 896 --out diag_896

Sorties : <out>_seuils.csv  et  <out>_pic_heatmap.csv
"""
import argparse
import importlib.util
import os.path as osp
from collections import deque

import cv2
import numpy as np
import pandas as pd
import yaml

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FIN = 3  # nombre d'images en entrée du modèle (frames_in)
BINS = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.01]
BIN_LABELS = ["<0.01", "0.01-0.05", "0.05-0.10", "0.10-0.25", "0.25-0.50", ">=0.50"]


# ---------------------------------------------------------------- modèle ----
class AttrDict(dict):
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
    import torch
    spec = importlib.util.spec_from_file_location(
        "wasb_hrnet", osp.join(repo, "src", "models", "hrnet.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with open(osp.join(repo, "src", "configs", "model", "wasb.yaml")) as f:
        cfg = to_attr(yaml.safe_load(f))
    model = mod.HRNet(cfg)
    # weights_only=False : à n'utiliser que sur un fichier de source fiable
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = {k[7:] if k.startswith("module.") else k: v
             for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, cfg


def make_infer(model, device):
    """Fonction (liste de 3 tableaux 3xHxW) -> heatmaps 3xHxW (sigmoïde appliquée)."""
    import torch

    @torch.no_grad()
    def infer(frames_np):
        x = torch.from_numpy(np.concatenate(frames_np, axis=0)).unsqueeze(0).to(device)
        out = model(x)[0]
        return torch.sigmoid(out)[0].cpu().numpy()
    return infer


# ------------------------------------------------------- pré/post-traitement --
def make_affine(w, h, inp_w, inp_h):
    k = min(inp_w / float(w), inp_h / float(h))
    return np.array([[k, 0, inp_w / 2.0 - k * w / 2.0],
                     [0, k, inp_h / 2.0 - k * h / 2.0]], dtype=np.float32)


def preprocess(frame_bgr, M, inp_w, inp_h):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    warped = cv2.warpAffine(rgb, M, (inp_w, inp_h), flags=cv2.INTER_LINEAR)
    x = (warped.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def detect_blobs(hm, thr):
    """Candidats = composantes connexes de (heatmap > thr), centre pondéré par
    la heatmap, score = somme des poids (comme le dépôt, use_hm_weight=True)."""
    xys, scores = [], []
    if hm.max() > thr:
        _, hm_th = cv2.threshold(hm, thr, 1, cv2.THRESH_BINARY)
        n, labels = cv2.connectedComponents(hm_th.astype(np.uint8))
        for m in range(1, n):
            ys, xs = np.where(labels == m)
            ws = hm[ys, xs]
            s = ws.sum()
            xys.append(np.array([(xs * ws).sum() / s, (ys * ws).sum() / s]))
            scores.append(float(s))
    return xys, scores


def peak_near(hm, u, v, r):
    """Valeur maximale de la heatmap dans un carré de demi-côté r autour de (u, v)."""
    h, w = hm.shape
    u0, u1 = int(round(u)) - r, int(round(u)) + r + 1
    v0, v1 = int(round(v)) - r, int(round(v)) + r + 1
    if u1 <= 0 or v1 <= 0 or u0 >= w or v0 >= h:
        return np.nan                     # la balle est hors de la zone analysée
    return float(hm[max(0, v0):min(h, v1), max(0, u0):min(w, u1)].max())


# ------------------------------------------------------------- diagnostic ----
def run_diagnostic(video, gt, infer, thresholds, roi, inp_w, inp_h, radius):
    """Retourne {frame: {"hm_max", "peak", "cands": {seuil: [(x, y, score), ...]}}}
    pour chaque image annotée traitée (coordonnées en pixels de la vidéo)."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir {video}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if roi:
        x0, y0, x1, y1 = [int(v) for v in roi.split(",")]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    M = make_affine(x1 - x0, y1 - y0, inp_w, inp_h)
    Minv = cv2.invertAffineTransform(M)
    k = float(M[0, 0])
    r_net = max(1, int(round(radius * k)))
    print(f"Vidéo {W}x{H} | zone {x1-x0}x{y1-y0} -> réseau {inp_w}x{inp_h} "
          f"(facteur {k:.3f}) | rayon de recherche {radius:g}px = {r_net}px réseau")

    fmin, fmax = int(gt.index.min()), int(gt.index.max())
    s0 = (fmin // FIN) * FIN          # fenêtres alignées sur des multiples de 3
    cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
    buf = deque(maxlen=FIN)
    recs = {}
    # fin de la dernière fenêtre qui couvre fmax (fenêtres de 3 images alignées sur s0)
    last_end = s0 + (FIN - 1) + -(-(fmax - s0 - (FIN - 1)) // FIN) * FIN if fmax > s0 + FIN - 1 \
        else s0 + FIN - 1
    f = s0 - 1
    while f < last_end:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        buf.append(preprocess(frame[y0:y1, x0:x1], M, inp_w, inp_h))
        if f - s0 >= FIN - 1 and (f - s0 - (FIN - 1)) % FIN == 0:
            hms = infer(list(buf))
            for j in range(FIN):
                fr = f - (FIN - 1) + j
                if fr not in gt.index:
                    continue
                hm = hms[j]
                rec = {"hm_max": float(hm.max()), "peak": np.nan, "cands": {}}
                g = gt.loc[fr]
                if int(g["visible"]) == 1:
                    u, v = M @ np.array([g["x"] - x0, g["y"] - y0, 1.0])
                    rec["peak"] = peak_near(hm, u, v, r_net)
                for thr in thresholds:
                    xys, scores = detect_blobs(hm, thr)
                    lst = []
                    for xy, sc in zip(xys, scores):
                        p = cv2.transform(xy.reshape(1, 1, 2).astype(np.float32), Minv)[0, 0]
                        lst.append((float(p[0] + x0), float(p[1] + y0), sc))
                    rec["cands"][thr] = lst
                recs[fr] = rec
            if len(recs) and len(recs) % 20 == 0:
                print(f"  {len(recs)} images annotées traitées...", flush=True)
    cap.release()
    return recs


def table_peaks(gt, recs, y_split):
    rows = []
    for fr, rec in recs.items():
        g = gt.loc[fr]
        if int(g["visible"]) == 1:
            rows.append({"frame": fr, "zone": "loin" if g["y"] < y_split else "proche",
                         "x": g["x"], "y": g["y"], "pic_heatmap_a_la_balle": rec["peak"],
                         "max_heatmap_image": rec["hm_max"]})
    return pd.DataFrame(rows)


def summarize_peaks(dfp):
    out = []
    for zone in ("loin", "proche", "toutes"):
        d = dfp if zone == "toutes" else dfp[dfp["zone"] == zone]
        vals = d["pic_heatmap_a_la_balle"]
        n_out = int(vals.isna().sum())
        vals = vals.dropna()
        row = {"zone": zone, "balles": len(d), "hors_zone": n_out,
               "mediane": round(float(vals.median()), 3) if len(vals) else np.nan}
        counts = pd.cut(vals, BINS, labels=BIN_LABELS, right=False).value_counts()
        for lab in BIN_LABELS:
            c = int(counts.get(lab, 0))
            row[lab] = f"{c} ({100 * c / len(vals):.0f}%)" if len(vals) else "-"
        out.append(row)
    return pd.DataFrame(out)


def table_thresholds(gt, recs, thresholds, tol, y_split):
    rows = []
    for thr in thresholds:
        acc = {z: dict(n_gt=0, det=0, ok=0, wrong=0, fake=0, oracle=0)
               for z in ("loin", "proche", "toutes")}
        n_abs, cand_abs = 0, 0
        for fr, rec in recs.items():
            g = gt.loc[fr]
            cands = rec["cands"][thr]
            best = max(cands, key=lambda c: c[2]) if cands else None
            if int(g["visible"]) == 1:
                zs = ["toutes", "loin" if g["y"] < y_split else "proche"]
                d_best = np.hypot(best[0] - g["x"], best[1] - g["y"]) if best else np.inf
                any_ok = any(np.hypot(c[0] - g["x"], c[1] - g["y"]) <= tol for c in cands)
                for z in zs:
                    acc[z]["n_gt"] += 1
                    acc[z]["oracle"] += int(any_ok)
                    if best:
                        acc[z]["det"] += 1
                        acc[z]["ok" if d_best <= tol else "wrong"] += 1
            else:
                n_abs += 1
                cand_abs += len(cands)
                if best:
                    zs = ["toutes", "loin" if best[1] < y_split else "proche"]
                    for z in zs:
                        acc[z]["det"] += 1
                        acc[z]["fake"] += 1
        for z, a in acc.items():
            rows.append({
                "seuil": thr, "zone": z, "balles": a["n_gt"], "detections": a["det"],
                "OK": a["ok"], "mal_placees": a["wrong"], "fausses": a["fake"],
                "rappel_%": round(100 * a["ok"] / a["n_gt"], 1) if a["n_gt"] else np.nan,
                "precision_%": round(100 * a["ok"] / a["det"], 1) if a["det"] else np.nan,
                "rappel_oracle_%": round(100 * a["oracle"] / a["n_gt"], 1) if a["n_gt"] else np.nan,
                "candidats_par_image_sans_balle":
                    round(cand_abs / n_abs, 2) if (z == "toutes" and n_abs) else np.nan,
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--gt", required=True, help="CSV de annotate_ball.py")
    ap.add_argument("--roi", default=None)
    ap.add_argument("--inp-width", type=int, default=None,
                    help="largeur d'entrée du réseau (défaut 512 = valeur d'entraînement)")
    ap.add_argument("--thresholds", default="0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5")
    ap.add_argument("--tol", type=float, default=10.0)
    ap.add_argument("--y-split", type=float, default=360.0)
    ap.add_argument("--radius", type=float, default=10.0,
                    help="rayon (px vidéo) autour de la vraie balle pour lire le pic de heatmap")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--out", default="diag")
    args = ap.parse_args()

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA indisponible. Utilisez --device cpu.")
    device = torch.device(args.device)
    model, cfg = load_hrnet(args.repo, args.weights, device)
    if args.inp_width:
        inp_w, inp_h = args.inp_width, args.inp_width * 9 // 16
    else:
        inp_w, inp_h = cfg["inp_width"], cfg["inp_height"]
    infer = make_infer(model, device)

    gt = pd.read_csv(args.gt).drop_duplicates("frame", keep="last").set_index("frame").sort_index()
    gt["visible"] = gt["visible"].astype(int)
    thresholds = [float(t) for t in args.thresholds.split(",")]
    print(f"{len(gt)} images annotées ({int((gt.visible == 1).sum())} avec balle). "
          f"Seuils testés : {thresholds}")

    recs = run_diagnostic(args.video, gt, infer, thresholds, args.roi, inp_w, inp_h, args.radius)
    missing = [fr for fr in gt.index if fr not in recs]
    if missing:
        print(f"Attention : {len(missing)} images annotées non traitées (ex. {missing[:5]}).")

    dfp = table_peaks(gt, recs, args.y_split)
    dft = table_thresholds(gt, recs, thresholds, args.tol, args.y_split)
    dfp.to_csv(f"{args.out}_pic_heatmap.csv", index=False)
    dft.to_csv(f"{args.out}_seuils.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== 1. Valeur de la heatmap à l'endroit de la vraie balle ===")
    print("(répartition des balles annotées selon le pic de heatmap dans un rayon "
          f"de {args.radius:g}px)")
    print(summarize_peaks(dfp).to_string(index=False))
    print(f"\n=== 2. Rappel / précision par seuil (tolérance {args.tol:g}px, "
          f"sans suivi ni nettoyage) ===")
    print(dft.to_string(index=False))
    print(f"\nFichiers : {args.out}_pic_heatmap.csv, {args.out}_seuils.csv")
    print("Contrôle : à seuil 0.25, le rappel doit être proche de celui de 'brut025' "
          "(mêmes réglages). Sinon, il y a un décalage à chercher.")


if __name__ == "__main__":
    main()