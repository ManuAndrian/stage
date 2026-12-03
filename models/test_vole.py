import argparse
import math
import sys
import numpy as np
import pandas as pd

MAX_DELAI_REBOND_AVANT_VOLEE_S = 0.50
MAX_FRAMES_REBOND_AVANT = 15
MIN_ECART_FRAMES_VOLEE = 12


def calculer_cinematique(df_balle):
    vis = df_balle[df_balle["visible"] == 1].sort_values("frame").reset_index(drop=True)
    if vis.empty:
        return vis
    vis = vis.copy()
    vis["dt"] = vis["frame"].diff()
    vis["dx"] = vis["x"].diff()
    vis["dy"] = vis["y"].diff()
    vis["vx"] = vis["dx"] / vis["dt"]
    vis["vy"] = vis["dy"] / vis["dt"]
    vis["v"] = np.hypot(vis["vx"], vis["vy"])
    return vis


def _a_rebond_avant(vis, idx, fps=30.0, max_delai_s=MAX_DELAI_REBOND_AVANT_VOLEE_S):
    """Vérifie s'il y a eu un rebond local net (pic bas prononcé de y) juste avant `idx`."""
    fps_eff = fps if fps and fps > 0 else 30.0
    frame_actuelle = float(vis.loc[idx, "frame"])
    max_dt_frames = min(MAX_FRAMES_REBOND_AVANT, max_delai_s * fps_eff)

    start_j = max(1, idx - MAX_FRAMES_REBOND_AVANT)
    for j in range(start_j, idx):
        f_j = float(vis.loc[j, "frame"])
        if (frame_actuelle - f_j) > max_dt_frames:
            continue
        y_prev = float(vis.loc[j - 1, "y"])
        y_mid = float(vis.loc[j, "y"])
        y_next = float(vis.loc[j + 1, "y"])
        if y_mid >= y_prev and y_mid >= y_next and (y_mid - min(y_prev, y_next)) >= 15.0:
            return True, int(f_j)
    return False, None


def _angle_deg_entre_vecteurs(vx1, vy1, vx2, vy2, v1, v2):
    if v1 <= 1e-6 or v2 <= 1e-6:
        return 0.0
    cos_theta = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (v1 * v2)))
    return math.degrees(math.acos(cos_theta))


def _vitesse_suivante_valide(vis, i, max_lookahead=2):
    """Récupère la prochaine vitesse utile après `i` (en tolérant un micro-point lent à i+1)."""
    for k in range(1, max_lookahead + 1):
        if i + k >= len(vis):
            break
        dt_k = vis.loc[i + k, "dt"]
        if pd.notna(dt_k) and 0 < dt_k <= 3:
            vx_k = float(vis.loc[i + k, "vx"])
            vy_k = float(vis.loc[i + k, "vy"])
            v_k = float(vis.loc[i + k, "v"])
            if 15.0 <= v_k <= 70.0:
                return vx_k, vy_k, v_k, int(vis.loc[i + k, "frame"])
    return None, None, None, None


def detecter_volees_csv(csv_path, fps=30.0, y_lointain_max=540.0):
    df = pd.read_csv(csv_path)
    vis = calculer_cinematique(df)
    detections = []

    for i in range(1, len(vis) - 1):
        dt_av = vis.loc[i, "dt"]
        if pd.isna(dt_av) or dt_av <= 0 or dt_av > 3:
            continue

        vx_av = float(vis.loc[i, "vx"])
        vy_av = float(vis.loc[i, "vy"])
        v_av = float(vis.loc[i, "v"])
        if v_av < 8.0 or v_av > 70.0:
            continue

        vx_ap, vy_ap, v_ap, _ = _vitesse_suivante_valide(vis, i, max_lookahead=2)
        if vx_ap is None:
            continue

        # Ignorer les sauts aberrants d'un seul frame (aller-retour immédiat)
        if i + 2 < len(vis):
            vx_ap2 = float(vis.loc[i + 2, "vx"]) if pd.notna(vis.loc[i + 2, "vx"]) else vx_ap
            if (vx_av * vx_ap < 0) and (vx_ap * vx_ap2 < 0) and max(abs(vx_ap), abs(vx_ap2)) > 65.0:
                continue

        rebond_avant, _ = _a_rebond_avant(vis, i, fps=fps)
        if rebond_avant:
            continue

        frame_val = int(vis.loc[i, "frame"])
        x_val = float(vis.loc[i, "x"])
        y_val = float(vis.loc[i, "y"])
        cote = "lointain" if y_val <= y_lointain_max else "proche"
        angle_deg = _angle_deg_entre_vecteurs(vx_av, vy_av, vx_ap, vy_ap, v_av, v_ap)
        delta_v = abs(v_ap - v_av)

        # 1. Retournement latéral rapide en l'air
        inversion_x = (vx_av * vx_ap < 0) and abs(vx_av) >= 4.0 and abs(vx_ap) >= 8.0
        sig_retournement = inversion_x and max(v_av, v_ap) >= 20.0 and angle_deg >= 25.0

        # 2. Accélération franche de vx en l'air
        vx_ratio = abs(vx_ap) / max(abs(vx_av), 1.0)
        sig_acceleration = (
            abs(vx_ap) >= 15.0
            and vx_ratio >= 2.5
            and delta_v >= 6.0
            and v_ap >= 22.0
        )

        # 3. Volée côté lointain avec trajectoire ascendante modérée
        sig_lointain = (
            cote == "lointain"
            and (-35.0 < vy_ap <= -15.0)
            and v_ap >= 18.0
            and abs(vx_ap) >= 3.0
            and (angle_deg >= 15.0 or delta_v >= 8.0)
        )

        raisons = []
        if sig_retournement:
            raisons.append("retournement_x")
        if sig_acceleration:
            raisons.append("acceleration_air")
        if sig_lointain:
            raisons.append("lointain_montant")

        if raisons:
            bonus_retourn = 15.0 if sig_retournement else 0.0
            detections.append({
                "frame": frame_val,
                "x": round(x_val, 1),
                "y": round(y_val, 1),
                "cote": cote,
                "vx_av": round(vx_av, 2),
                "vx_ap": round(vx_ap, 2),
                "vy_ap": round(vy_ap, 2),
                "v_av": round(v_av, 2),
                "v_ap": round(v_ap, 2),
                "angle": round(angle_deg, 1),
                "score_sel": v_ap + angle_deg * 0.25 + bonus_retourn,
                "signaux": "+".join(raisons),
            })

    groupees = []
    for d in detections:
        if not groupees or (d["frame"] - groupees[-1]["frame"]) > MIN_ECART_FRAMES_VOLEE:
            groupees.append(d)
        else:
            prev = groupees[-1]
            merged_signals = "+".join(sorted(set((prev["signaux"] + "+" + d["signaux"]).split("+"))))
            if d["score_sel"] > prev["score_sel"]:
                merged = dict(d)
                merged["signaux"] = merged_signals
                groupees[-1] = merged
            else:
                prev["signaux"] = merged_signals

    return groupees


def main():
    parser = argparse.ArgumentParser(description="Test isolé de détection de volées sur CSV balle.")
    parser.add_argument("csv_files", nargs="+", help="Chemins vers un ou plusieurs fichiers *_ball.csv")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--y-lointain-max", type=float, default=540.0)
    args = parser.parse_args()

    for path in args.csv_files:
        res = detecter_volees_csv(path, fps=args.fps, y_lointain_max=args.y_lointain_max)
        print(f"\n=== {path} ({len(res)} détection(s) groupée(s)) ===")
        if not res:
            print("Aucune volée détectée.")
            continue
        for r in res:
            print(
                f"  frame={r['frame']} | pos=({r['x']}, {r['y']}) | cote={r['cote']} | "
                f"vx={r['vx_av']}->{r['vx_ap']} | vy_ap={r['vy_ap']} | v={r['v_av']}->{r['v_ap']} | "
                f"ang={r['angle']}° | [{r['signaux']}]"
            )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Usage : python models\\test_vole.py test\\vol4_ball.csv test\\vol5_ball.csv")
    else:
        main()