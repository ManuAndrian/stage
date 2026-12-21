r"""
Détection de balle WASB sur une vidéo (CPU ou CUDA), sans Hydra.
Version "impact" : conçue pour ne plus perdre la balle à la frappe (flou, occlusion,
changement brutal de direction).

Réutilise models/hrnet.py et configs/model/wasb.yaml du dépôt nttcom/WASB-SBDT.

Améliorations par rapport à run_video.py :
  1. Seuil bas (--score-threshold, défaut 0.25) pour garder les balles floues dont
     le pic de heatmap est faible, MAIS une nouvelle trajectoire n'est démarrée que si
     le pic dépasse --thr-init (défaut 0.5) : on reste exigeant au départ, permissif
     pendant le suivi.
  2. Tracker prédictif : porte (gate) autour de la position prédite OU de la dernière
     position connue (la balle rebrousse chemin à la frappe), tolérance de --max-gap
     images sans détection au lieu d'une réinitialisation immédiate.
  3. Avec --step 1, les heatmaps des 3 fenêtres qui voient une même image sont
     moyennées (au lieu d'empiler des candidats en double).
  4. SECONDE PASSE (--refine, activée par défaut) : sur les trous du suivi, le réseau
     est relancé sur un crop zoomé centré sur la position attendue de la balle (la
     balle y occupe plus de pixels), éventuellement avec netteté accrue (--sharpen).
     Les candidats retrouvés sont réinjectés dans le tracker.
  5. Trous restants : reconstruits par l'intersection des trajectoires avant/après
     (point d'impact) au lieu d'une interpolation linéaire qui coupe le coin.
     Ces points sont marqués visible=2 dans le CSV.
  6. Le filtre de vitesse aval est réglable (--vmax, défaut 250 px/image ; 0 = pas
     de filtre). 140 px/image masquait justement les vraies détections à l'impact.
  7. --no-overlay : ne génère pas la vidéo de contrôle (gain de temps, le CSV est
     entièrement écrit avant).

Colonnes du CSV : frame, x, y, visible (1 = détecté, 2 = reconstruit, 0 = rien),
score, src (full / refine / interp).

Exemple (PowerShell, une seule ligne — le ^ de cmd ne marche pas dans PowerShell) :
  python run_video_thr05.py --repo C:\chemin\WASB-SBDT --weights C:\chemin\WASB-SBDT\pretrained_weights\wasb_tennis_best.pth.tar --video match.mp4 --out test_lo --step 3 --device cuda
"""
import argparse
import csv
import importlib.util
import os
import os.path as osp
import sys
import time
from collections import deque

import cv2
import numpy as np
import torch
import yaml

DEFAULT_MAX_DISP = 300  # tracker.max_disp du dépôt (pixels de l'image d'origine)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ------------------------------------------------------------------ utilitaires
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
    spec = importlib.util.spec_from_file_location(
        "wasb_hrnet", osp.join(repo, "src", "models", "hrnet.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with open(osp.join(repo, "src", "configs", "model", "wasb.yaml")) as f:
        cfg = to_attr(yaml.safe_load(f))

    model = mod.HRNet(cfg)
    if weights:
        # weights_only=False : le checkpoint contient plus que des tenseurs.
        # À n'utiliser que sur un fichier de source fiable (dépôt officiel).
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        state = ckpt["model_state_dict"]
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
    else:
        print("ATTENTION : aucun poids chargé (modèle aléatoire, test technique uniquement)")
    model.to(device).eval()
    return model, cfg


def make_affine(w, h, inp_w, inp_h):
    """Échelle uniforme min(inp_w/w, inp_h/h), image centrée, bords noirs si besoin."""
    k = min(inp_w / float(w), inp_h / float(h))
    return np.array([[k, 0, inp_w / 2.0 - k * w / 2.0],
                     [0, k, inp_h / 2.0 - k * h / 2.0]], dtype=np.float32)


def sharpen_img(img):
    """Netteté (unsharp mask) : aide un peu sur le flou de bougé léger."""
    blur = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.6, blur, -0.6, 0)


def preprocess(frame_bgr, M, inp_w, inp_h, sharpen=False):
    if sharpen:
        frame_bgr = sharpen_img(frame_bgr)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    warped = cv2.warpAffine(rgb, M, (inp_w, inp_h), flags=cv2.INTER_LINEAR)
    x = (warped.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))  # 3 x H x W


def detect_blobs(hm, thr):
    """Composantes connexes de la heatmap > thr ; position = barycentre pondéré.
    Renvoie positions, scores (somme des poids) et pics."""
    xys, scores, peaks = [], [], []
    if hm.max() > thr:
        _, hm_th = cv2.threshold(hm, thr, 1, cv2.THRESH_BINARY)
        n, labels = cv2.connectedComponents(hm_th.astype(np.uint8))
        for m in range(1, n):
            ys, xs = np.where(labels == m)
            ws = hm[ys, xs]
            s = ws.sum()
            xys.append(np.array([(xs * ws).sum() / s, (ys * ws).sum() / s]))
            scores.append(float(s))
            peaks.append(float(ws.max()))
    return xys, scores, peaks


@torch.no_grad()
def run_window(model, frames_t, device):
    x = torch.cat(frames_t, dim=0).unsqueeze(0).to(device)   # 1 x 9 x H x W
    out = model(x)[0]                                        # 1 x 3 x H x W
    return torch.sigmoid(out)[0].cpu().numpy()               # 3 x H x W


# ------------------------------------------------------------------ moteur OpenVINO (CPU Intel)
class ModeleOpenVINO:
    """Se comporte comme le modèle PyTorch pour run_window : model(x)[0] -> tenseur 1 x 3 x H x W."""

    def __init__(self, compile_ov):
        self.compile_ov = compile_ov

    def __call__(self, x):
        sortie = self.compile_ov(x.cpu().numpy())[0]
        return [torch.from_numpy(np.asarray(sortie))]


class _Enveloppe(torch.nn.Module):
    """Le modèle renvoie une structure indexable : on n'exporte que la sortie [0]."""

    def __init__(self, modele):
        super().__init__()
        self.modele = modele

    def forward(self, x):
        return self.modele(x)[0]


def charger_openvino(model, onnx_path, inp_w, inp_h, fin):
    """Exporte le modèle en ONNX (une seule fois, fichier réutilisé) puis le compile pour le CPU."""
    import openvino as ov

    if not osp.exists(onnx_path):
        print(f"Export ONNX (une seule fois) : {onnx_path}", flush=True)
        x = torch.randn(1, 3 * fin, inp_h, inp_w)
        tmp = onnx_path + ".tmp"
        enveloppe = _Enveloppe(model).eval()
        try:
            torch.onnx.export(enveloppe, x, tmp, input_names=["x"], output_names=["y"],
                              opset_version=17, dynamo=False)
        except TypeError:       # PyTorch ancien : l'argument dynamo n'existe pas
            torch.onnx.export(enveloppe, x, tmp, input_names=["x"], output_names=["y"],
                              opset_version=17)
        os.replace(tmp, onnx_path)

    compile_ov = ov.Core().compile_model(onnx_path, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    return ModeleOpenVINO(compile_ov)


def choisir_backend(args, model, inp_w, inp_h, fin):
    """OpenVINO si possible (CPU, poids chargés), sinon PyTorch. Jamais de plantage en mode auto."""
    if args.backend == "torch" or args.device != "cpu" or not args.weights:
        print("Moteur : PyTorch", flush=True)
        return model
    try:
        dossier = osp.dirname(osp.abspath(args.weights))
        onnx_path = osp.join(dossier, f"wasb_hrnet_{inp_w}x{inp_h}.onnx")
        moteur = charger_openvino(model, onnx_path, inp_w, inp_h, fin)
        print("Moteur : OpenVINO", flush=True)
        return moteur
    except Exception as e:
        if args.backend == "openvino":
            raise
        print(f"OpenVINO indisponible ({e}) : PyTorch utilisé", flush=True)
        return model


# ------------------------------------------------------------------ tracker
def track_predictive(dets_per_frame, n_frames, max_disp, thr_init, max_gap,
                     gate0, gate_grow):
    """Suivi tolérant aux trous.
    - démarrage : candidat avec pic >= thr_init
    - suivi     : candidat le plus cohérent dans la porte autour de la position
                  prédite (vitesse constante) ou de la dernière position connue
                  (cas d'un rebond/frappe où la balle rebrousse chemin)
    - abandon   : après max_gap images consécutives sans candidat acceptable
    Renvoie une liste de (x, y, visible, score, src)."""
    res = []
    pos, vel, gap = None, np.zeros(2), 0
    for f in range(n_frames):
        cands = dets_per_frame.get(f, [])
        chosen = None
        if pos is None:
            c = [d for d in cands if d["peak"] >= thr_init]
            if c:
                chosen = max(c, key=lambda d: d["score"])
                vel = np.zeros(2)
        else:
            pred = pos + vel * (gap + 1)
            gate = min(gate0 + gate_grow * gap, max_disp * (gap + 1))
            scored = []
            for d in cands:
                dist = min(np.linalg.norm(d["xy"] - pred), np.linalg.norm(d["xy"] - pos))
                if dist < gate:
                    scored.append((d["score"] / (1.0 + dist / 100.0), d))
            if scored:
                chosen = max(scored, key=lambda t: t[0])[1]
        if chosen is not None:
            new = chosen["xy"]
            if pos is not None:
                vel = (new - pos) / (gap + 1)
            pos, gap = new, 0
            res.append((new[0], new[1], 1, chosen["score"], chosen.get("src", "full")))
        else:
            if pos is not None:
                gap += 1
                if gap > max_gap:
                    pos = None
            res.append((np.nan, np.nan, 0, 0.0, ""))
    return res


# ------------------------------------------------------------------ trous / impact
def fill_gap_positions(pa, va, pb, vb, n):
    """Positions des n images manquantes entre pa (avant) et pb (après).
    Si les directions avant/après sont connues et se croisent entre les deux points,
    la trajectoire passe par le point d'impact (intersection) ; sinon linéaire."""
    def linear():
        return [pa + (pb - pa) * (k + 1) / (n + 1) for k in range(n)]

    if va is None or vb is None:
        return linear()
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na < 1e-6 or nb < 1e-6:
        return linear()
    A = np.array([va, -vb]).T
    if abs(np.linalg.det(A)) / (na * nb) < 0.05:     # quasi colinéaires
        return linear()
    t, s = np.linalg.solve(A, pb - pa)
    lim = 3.0 * (n + 1)
    if not (0 < t < lim and 0 < -s < lim):           # l'intersection doit être « entre »
        return linear()
    impact = pa + t * va
    d1, d2 = np.linalg.norm(impact - pa), np.linalg.norm(pb - impact)
    if d1 + d2 < 1e-6:
        return linear()
    T = (n + 1) * d1 / (d1 + d2)                     # instant de l'impact (en images)
    pts = []
    for k in range(1, n + 1):
        if k <= T:
            pts.append(pa + (impact - pa) * (k / T))
        else:
            pts.append(impact + (pb - impact) * ((k - T) / (n + 1 - T)))
    return pts


def find_gaps(X, Y, V, max_gap):
    """Trous (a, b, n) entre deux détections réelles (V==1), 1 <= n <= max_gap.
    Renvoie aussi les vitesses avant/après si elles sont mesurables."""
    idx = np.where(V == 1)[0]
    gaps = []
    for a, b in zip(idx[:-1], idx[1:]):
        n = b - a - 1
        if 1 <= n <= max_gap:
            pa = np.array([X[a], Y[a]])
            pb = np.array([X[b], Y[b]])
            va = np.array([X[a], Y[a]]) - np.array([X[a - 1], Y[a - 1]]) \
                if a >= 1 and V[a - 1] == 1 else None
            vb = np.array([X[b + 1], Y[b + 1]]) - np.array([X[b], Y[b]]) \
                if b + 1 < len(V) and V[b + 1] == 1 else None
            gaps.append((a, b, n, pa, va, pb, vb))
    return gaps


# ------------------------------------------------------------------ seconde passe
def refine_pass(args, model, device, targets, n_read, W, H, inp_w, inp_h, fin, k_full):
    """Relance le réseau sur un crop zoomé centré sur la position attendue, pour chaque
    image cible. Renvoie {frame: [candidats]} (coordonnées image complète)."""
    pending = {}
    for f, c in targets.items():
        s = min(max(f - 1, 0), n_read - fin)         # fenêtre de `fin` images contenant f
        pending.setdefault(s + fin - 1, []).append((f, f - s, c))
    first = min(pending) - (fin - 1)
    last = max(pending)

    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start + first)
    buf = deque(maxlen=fin)
    new = {}
    cw = min(args.refine_width, W)
    ch = min(int(round(cw * 9 / 16)), H)
    M = make_affine(cw, ch, inp_w, inp_h)
    Minv = cv2.invertAffineTransform(M)
    area_norm = (k_full / float(M[0, 0])) ** 2       # ramène les scores à l'échelle « image complète »

    idx = first - 1
    while idx < last:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        buf.append(frame)
        if idx in pending and len(buf) == fin:
            for f, j, c in pending[idx]:
                xc = int(np.clip(c[0] - cw / 2, 0, W - cw))
                yc = int(np.clip(c[1] - ch / 2, 0, H - ch))
                tens = [preprocess(fr[yc:yc + ch, xc:xc + cw], M, inp_w, inp_h, args.sharpen)
                        for fr in buf]
                hm = run_window(model, tens, device)[j]
                xys, scores, peaks = detect_blobs(hm, args.refine_thr)
                for xy, sc, pk in zip(xys, scores, peaks):
                    full = cv2.transform(xy.reshape(1, 1, 2).astype(np.float32), Minv)[0, 0]
                    full = full.astype(np.float64) + np.array([xc, yc], dtype=np.float64)
                    if np.linalg.norm(full - c) < args.refine_radius:
                        new.setdefault(f, []).append(
                            {"xy": full, "score": sc * area_norm, "peak": pk, "src": "refine"})
    cap.release()
    return new


# ------------------------------------------------------------------ E/S
def save_csv(path, start, X, Y, V, S, SRC):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "visible", "score", "src"])
        for i in range(len(V)):
            vis = V[i] > 0
            w.writerow([start + i,
                        f"{X[i]:.2f}" if vis else "", f"{Y[i]:.2f}" if vis else "",
                        int(V[i]), f"{S[i]:.3f}", SRC[i]])


def track_to_arrays(track):
    X = np.array([t[0] for t in track], dtype=float)
    Y = np.array([t[1] for t in track], dtype=float)
    V = np.array([t[2] for t in track], dtype=int)
    S = np.array([t[3] for t in track], dtype=float)
    SRC = [t[4] for t in track]
    return X, Y, V, S, SRC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="dossier racine de WASB-SBDT")
    ap.add_argument("--weights", default=None, help="wasb_tennis_best.pth.tar")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--step", type=int, default=3, choices=[1, 3],
                    help="3 = rapide ; 1 = chaque image vue 3 fois, heatmaps moyennées "
                         "(3x plus lent, recommandé pour les impacts)")
    ap.add_argument("--roi", default=None, help="x0,y0,x1,y1 : zone analysée")
    ap.add_argument("--inp-width", type=int, default=None,
                    help="largeur d'entrée du réseau (défaut 512)")
    ap.add_argument("--score-threshold", type=float, default=0.25,
                    help="seuil BAS de la heatmap (candidats) ; défaut 0.25")
    ap.add_argument("--thr-init", type=float, default=0.5,
                    help="pic minimal pour DÉMARRER une trajectoire ; défaut 0.5")
    ap.add_argument("--max-gap", type=int, default=10,
                    help="images sans détection tolérées avant de perdre la balle")
    ap.add_argument("--gate0", type=float, default=100.0,
                    help="rayon de la porte autour de la prédiction (px)")
    ap.add_argument("--gate-grow", type=float, default=40.0,
                    help="agrandissement de la porte par image perdue (px)")
    ap.add_argument("--max-disp", type=float, default=DEFAULT_MAX_DISP,
                    help=f"déplacement max entre 2 images (défaut {DEFAULT_MAX_DISP})")
    # seconde passe
    ap.add_argument("--no-refine", action="store_true",
                    help="désactive la seconde passe zoomée sur les trous")
    ap.add_argument("--refine-width", type=int, default=960,
                    help="largeur (px vidéo) du crop zoomé ; plus petit = plus de zoom. "
                         "À tester : 640 / 800 / 960")
    ap.add_argument("--refine-thr", type=float, default=0.15,
                    help="seuil de heatmap dans la seconde passe")
    ap.add_argument("--refine-radius", type=float, default=150.0,
                    help="distance max (px) entre un candidat retrouvé et la position attendue")
    ap.add_argument("--refine-max-gap", type=int, default=12,
                    help="taille max d'un trou traité par la seconde passe")
    ap.add_argument("--sharpen", action="store_true",
                    help="renforce la netteté dans la seconde passe (flou de bougé)")
    # reconstruction
    ap.add_argument("--max-fill", type=int, default=8,
                    help="trous (images) comblés par reconstruction de l'impact ; 0 = désactivé")
    ap.add_argument("--vmax", type=float, default=250.0,
                    help="vitesse max (px/image) du filtre aval ; 0 = pas de filtre")
    ap.add_argument("--start", type=int, default=0, help="première frame")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = toute la vidéo")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--trail", type=int, default=12, help="longueur de la traînée")
    ap.add_argument("--court", default=None,
                    help="court.json pour le filtre (défaut : <repo>/court.json)")
    ap.add_argument("--no-overlay", action="store_true",
                    help="ne génère pas la vidéo de contrôle (plus rapide ; le CSV est "
                         "écrit en entier avant)")
    ap.add_argument("--backend", default="auto", choices=["auto", "torch", "openvino"],
                    help="moteur d'inférence : auto = OpenVINO si possible (CPU), sinon PyTorch")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA indisponible. Utilisez --device cpu.")

    device = torch.device(args.device)
    model, cfg = load_hrnet(args.repo, args.weights, device)
    inp_w, inp_h = ((args.inp_width, args.inp_width * 9 // 16) if args.inp_width
                    else (cfg["inp_width"], cfg["inp_height"]))
    fin = cfg["frames_in"]  # 3
    model = choisir_backend(args, model, inp_w, inp_h, fin)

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
    k_full = float(M[0, 0])
    print(f"Vidéo {W}x{H} @ {fps:.1f} fps | zone {cw}x{ch} -> réseau {inp_w}x{inp_h} "
          f"(facteur {k_full:.3f}) | device={args.device} | step={args.step} | "
          f"seuil bas={args.score_threshold} | seuil init={args.thr_init} | "
          f"max_gap={args.max_gap} | refine={'non' if args.no_refine else 'oui'}")

    # ---------------------------------------------------------------- passe 1
    dets = {}
    acc = {}                       # frame -> [somme des heatmaps, nombre de fenêtres]
    buf = deque(maxlen=fin)
    last_done_end = -1
    n_read = 0
    t0 = time.time()

    def finalize(f):
        s, c = acc.pop(f)
        hm = s / c
        xys, scores, peaks = detect_blobs(hm, args.score_threshold)
        for xy, sc, pk in zip(xys, scores, peaks):
            full = cv2.transform(xy.reshape(1, 1, 2).astype(np.float32), Minv)[0, 0]
            full = full.astype(np.float64) + np.array([x0, y0], dtype=np.float64)
            dets.setdefault(f, []).append({"xy": full, "score": sc, "peak": pk, "src": "full"})

    def process(end_idx):
        hms = run_window(model, [b[1] for b in buf], device)
        for j in range(fin):
            f = end_idx - fin + 1 + j
            if f in acc:
                acc[f][0] += hms[j]
                acc[f][1] += 1
            else:
                acc[f] = [hms[j].copy(), 1]
        # les images plus anciennes que cette fenêtre ne seront plus touchées
        for f in sorted(k for k in acc if k <= end_idx - fin):
            finalize(f)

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
        process(n_read - 1)
    for f in sorted(acc):
        finalize(f)
    el = time.time() - t0
    print(f"Passe 1 terminée : {n_read} frames en {el:.1f}s ({n_read/max(el,1e-9):.1f} frames/s)")

    def run_tracker():
        return track_predictive(dets, n_read, args.max_disp, args.thr_init,
                                args.max_gap, args.gate0, args.gate_grow)

    track = run_tracker()
    X, Y, V, S, SRC = track_to_arrays(track)
    n_vis1 = int(V.sum())
    print(f"Après passe 1 : balle retenue sur {n_vis1}/{n_read} frames")

    # ---------------------------------------------------------------- passe 2
    if not args.no_refine and n_read >= fin:
        targets = {}
        for a, b, n, pa, va, pb, vb in find_gaps(X, Y, V, args.refine_max_gap):
            pts = fill_gap_positions(pa, va, pb, vb, n)
            for k, p in enumerate(pts):
                targets[a + 1 + k] = p
        if targets:
            print(f"Passe 2 : {len(targets)} images à re-analyser en zoom "
                  f"(crop {min(args.refine_width, W)} px de large)")
            t1 = time.time()
            new = refine_pass(args, model, device, targets, n_read, W, H,
                              inp_w, inp_h, fin, k_full)
            for f, lst in new.items():
                dets.setdefault(f, []).extend(lst)
            track = run_tracker()
            X, Y, V, S, SRC = track_to_arrays(track)
            n_vis2 = int(V.sum())
            n_ref = sum(1 for s in SRC if s == "refine")
            print(f"Passe 2 terminée en {time.time()-t1:.1f}s : "
                  f"{n_vis2 - n_vis1:+d} frames retrouvées ({n_ref} issues du zoom)")
        else:
            print("Passe 2 : aucun trou à traiter")

    os.makedirs(args.out, exist_ok=True)
    base = osp.splitext(osp.basename(args.video))[0]
    csv_path = osp.join(args.out, f"{base}_ball.csv")
    save_csv(csv_path, args.start, X, Y, V, S, SRC)
    n_vis = int((V == 1).sum())
    print(f"CSV : {csv_path}  (balle détectée sur {n_vis}/{n_read} frames, "
          f"{100*n_vis/max(n_read,1):.1f} % ; ce n'est PAS une mesure de précision)")

    # ---------------------------------------------------------------- filtre aval
    court_json = args.court or osp.join(args.repo, "court.json")
    if args.vmax > 0 and osp.exists(court_json):
        try:
            sys.path.insert(0, osp.join(args.repo, "models"))
            sys.path.insert(0, osp.join(args.repo, "analyse"))
            sys.path.insert(0, osp.join(args.repo, "analyse", "balle"))
            import pandas as pd
            from filtrer_ball import charger_homographie_court, filtrer_balles
            df_csv = pd.read_csv(csv_path)
            df_csv = filtrer_balles(
                df_csv, H_px2m=charger_homographie_court(court_json), v_max_px=args.vmax)
            df_csv.to_csv(csv_path, index=False)
            n_filtre = int((df_csv["visible"] == 1).sum())
            print(f"Filtrage (v_max={args.vmax:.0f}px/image) : "
                  f"{n_vis - n_filtre} détections aberrantes masquées")
            # on reprend l'état filtré pour la reconstruction
            # (.copy() : to_numpy() de pandas >= 2.0 renvoie des tableaux read-only)
            X = pd.to_numeric(df_csv["x"], errors="coerce").to_numpy(dtype=float).copy()
            Y = pd.to_numeric(df_csv["y"], errors="coerce").to_numpy(dtype=float).copy()
            V = df_csv["visible"].fillna(0).to_numpy(dtype=int).copy()
            S = df_csv["score"].fillna(0).to_numpy(dtype=float).copy()
            SRC = (df_csv["src"].fillna("").tolist() if "src" in df_csv
                   else ["full" if v == 1 else "" for v in V])
        except Exception as e:
            print(f"Filtrage ignoré : {e}")
    elif args.vmax <= 0:
        print("Filtrage aval désactivé (--vmax 0)")

    # ---------------------------------------------------------------- reconstruction
    if args.max_fill > 0:
        n_fill = 0
        Vc = V.copy()
        for a, b, n, pa, va, pb, vb in find_gaps(X, Y, Vc, args.max_fill):
            pts = fill_gap_positions(pa, va, pb, vb, n)
            for k, p in enumerate(pts):
                i = a + 1 + k
                X[i], Y[i], V[i], S[i], SRC[i] = p[0], p[1], 2, 0.0, "interp"
                n_fill += 1
        save_csv(csv_path, args.start, X, Y, V, S, SRC)
        print(f"Reconstruction de l'impact : {n_fill} frames interpolées (visible=2)")

    # ---------------------------------------------------------------- fin sans vidéo de contrôle
    # Le CSV est entièrement écrit (filtré et reconstruit) : on peut s'arrêter ici.
    if args.no_overlay:
        print("Vidéo de contrôle ignorée (--no-overlay)")
        return

    # ---------------------------------------------------------------- vidéo de contrôle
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
        pts = [(int(X[k]), int(Y[k])) for k in range(max(0, i - args.trail), i + 1) if V[k] > 0]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(frame, a, b, (0, 255, 255), 2)
        if V[i] > 0:
            # rouge = détectée, vert = retrouvée par le zoom, orange = reconstruite
            col = (0, 0, 255)
            if V[i] == 2:
                col = (0, 165, 255)
            elif SRC[i] == "refine":
                col = (0, 255, 0)
            cv2.circle(frame, (int(X[i]), int(Y[i])), 8, col, 2)
        cv2.putText(frame, f"frame {args.start + i}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        vw.write(frame)
    vw.release()
    cap.release()
    print(f"Vidéo : {vpath}  (rouge=détectée, vert=zoom, orange=reconstruite)")


if __name__ == "__main__":
    main()