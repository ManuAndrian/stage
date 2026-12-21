r"""
Test OpenVINO : compare PyTorch et OpenVINO sur le réseau de détection de balle.
Ne modifie rien dans le pipeline : il mesure seulement la vitesse et l'écart des résultats.

À placer à côté de run_video_thr05.py (à la racine du projet).

Installation :
  pip install openvino onnx

Usage (PowerShell, une seule ligne) :
  python bench_openvino.py --repo . --weights pretrained_weigths\wasb_tennis_best.pth.tar
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_video_thr05 import load_hrnet  # noqa: E402


class Enveloppe(torch.nn.Module):
    """Le modèle renvoie une structure indexable : on n'exporte que la sortie [0]."""

    def __init__(self, modele):
        super().__init__()
        self.modele = modele

    def forward(self, x):
        return self.modele(x)[0]


def chronometrer(fonction, essais):
    fonction()                                   # échauffement, non compté
    t0 = time.time()
    for _ in range(essais):
        fonction()
    return (time.time() - t0) / essais


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--essais", type=int, default=5)
    ap.add_argument("--onnx", default="wasb_hrnet.onnx")
    args = ap.parse_args()

    modele, cfg = load_hrnet(args.repo, args.weights, torch.device("cpu"))
    inp_w, inp_h, fin = cfg["inp_width"], cfg["inp_height"], cfg["frames_in"]
    x = torch.randn(1, 3 * fin, inp_h, inp_w)
    print(f"Entrée du réseau : {tuple(x.shape)}")

    # ---------------------------------------------------------------- PyTorch
    def passe_torch():
        with torch.no_grad():
            return modele(x)[0]

    t_torch = chronometrer(passe_torch, args.essais)
    sortie_torch = passe_torch().numpy()
    print(f"PyTorch   : {t_torch:.2f} s par fenêtre")

    # ---------------------------------------------------------------- export ONNX
    print("Export ONNX...")
    try:
        torch.onnx.export(Enveloppe(modele).eval(), x, args.onnx,
                          input_names=["x"], output_names=["y"],
                          opset_version=17, dynamo=False)
    except TypeError:        # PyTorch plus ancien : l'argument dynamo n'existe pas
        torch.onnx.export(Enveloppe(modele).eval(), x, args.onnx,
                          input_names=["x"], output_names=["y"], opset_version=17)
    print(f"Modèle écrit : {args.onnx}")

    # ---------------------------------------------------------------- OpenVINO
    import openvino as ov

    core = ov.Core()
    compile_ov = core.compile_model(args.onnx, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    x_np = x.numpy()

    def passe_ov():
        return compile_ov(x_np)[0]

    t_ov = chronometrer(passe_ov, args.essais)
    sortie_ov = np.asarray(passe_ov())
    print(f"OpenVINO  : {t_ov:.2f} s par fenêtre")

    # ---------------------------------------------------------------- comparaison
    ecart = float(np.abs(sortie_torch - sortie_ov).max())
    sig_t = 1.0 / (1.0 + np.exp(-sortie_torch))
    sig_o = 1.0 / (1.0 + np.exp(-sortie_ov))
    ecart_heatmap = float(np.abs(sig_t - sig_o).max())

    print()
    print(f"Gain de vitesse     : x{t_torch / t_ov:.2f}")
    print(f"Écart max (sortie)  : {ecart:.2e}")
    print(f"Écart max (heatmap) : {ecart_heatmap:.2e}   (< 1e-3 = résultats équivalents)")
    est_h = 1742 / 3 * t_ov / 60
    print(f"Estimation pour 1742 images (step=3) : environ {est_h:.1f} min avec OpenVINO, "
          f"{1742 / 3 * t_torch / 60:.1f} min avec PyTorch")


if __name__ == "__main__":
    main()