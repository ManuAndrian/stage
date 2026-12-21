import argparse
import cv2
import numpy as np
import pandas as pd


def charger_homographie_court(court_json_path=None):
    """Charge l'homographie px -> mètres depuis court.json si présent,
    sinon utilise la calibration par défaut de ts2."""
    dst_m = np.float32([
        [0.0, 0.0],
        [10.97, 0.0],
        [10.97, 23.77],
        [0.0, 23.77],
    ])

    coins_px = None
    if court_json_path:
        import json
        with open(court_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "coins_px" in data:
            coins_px = np.float32(data["coins_px"])
        elif "corners" in data:
            coins_px = np.float32(data["corners"])

    if coins_px is None:
        coins_px = np.float32([
            [525.5999755859375, 324.0],
            [1378.800048828125, 326.3999938964844],
            [1723.199951171875, 870.0],
            [196.8000030517578, 866.4000244140625],
        ])

    return cv2.getPerspectiveTransform(coins_px, dst_m)


def interpoler_trous(df_ball: pd.DataFrame, max_trou: int = 15):
    """Comble les trous courts (<= max_trou frames) entre deux détections visibles
    par interpolation linéaire. Les points créés ont visible=1 et source="interp"
    (Balle.from_csv et separation.py les ignorent par défaut)."""
    if df_ball is None or df_ball.empty:
        return df_ball
    if "source" not in df_ball.columns:
        df_ball = df_ball.copy()
        df_ball["source"] = "raw"

    vis = df_ball[df_ball["visible"] == 1].sort_values("frame")
    if len(vis) < 2:
        return df_ball

    lignes = []
    frames = vis["frame"].to_numpy()
    xs = vis["x"].to_numpy(dtype=float)
    ys = vis["y"].to_numpy(dtype=float)
    for k in range(len(vis) - 1):
        f0, f1 = int(frames[k]), int(frames[k + 1])
        trou = f1 - f0 - 1
        if 0 < trou <= max_trou:
            for f in range(f0 + 1, f1):
                t = (f - f0) / (f1 - f0)
                lignes.append({
                    "frame": f,
                    "x": float(xs[k] + t * (xs[k + 1] - xs[k])),
                    "y": float(ys[k] + t * (ys[k + 1] - ys[k])),
                    "visible": 1,
                    "source": "interp",
                })

    if not lignes:
        return df_ball
    return pd.concat([df_ball, pd.DataFrame(lignes)], ignore_index=True).sort_values("frame")


def filtrer_balles(
    df_ball: pd.DataFrame,
    H_px2m=None,
    v_max_px: float = 140.0,
    x_bounds: tuple = (-2.0, 13.0),
    y_bounds: tuple = (-20.0, 40.0),
    retourner_stats: bool = False,
    max_trou_interp: int = 0,
):
    """Filtre les sauts aberrants du tracker et les détections hors zone de jeu
    (ex. balle dans la main d'un ramasseur sur le côté) en mettant visible=0."""
    if df_ball is None or df_ball.empty:
        return (df_ball, {"masques_saut": 0, "masques_hors_zone": 0}) if retourner_stats else df_ball

    out = df_ball.copy()
    vis_idx = out[out["visible"] == 1].sort_values("frame").index.tolist()
    if len(vis_idx) < 2:
        return (out, {"masques_saut": 0, "masques_hors_zone": 0}) if retourner_stats else out

    prev_i = None
    masques_saut = 0
    masques_hors_zone = 0

    for i in vis_idx:
        if prev_i is None:
            prev_i = i
            continue

        dt = float(out.loc[i, "frame"] - out.loc[prev_i, "frame"])
        if dt <= 0:
            dt = 1.0

        dist = float(np.hypot(
            out.loc[i, "x"] - out.loc[prev_i, "x"],
            out.loc[i, "y"] - out.loc[prev_i, "y"],
        ))
        v_px = dist / dt

        hors_zone = False
        if H_px2m is not None:
            pt = np.float32([[[out.loc[i, "x"], out.loc[i, "y"]]]])
            xm, ym = cv2.perspectiveTransform(pt, H_px2m)[0][0]
            if not (x_bounds[0] <= xm <= x_bounds[1] and y_bounds[0] <= ym <= y_bounds[1]):
                hors_zone = True

        if v_px > v_max_px:
            out.loc[i, "visible"] = 0
            masques_saut += 1
        elif hors_zone and v_px > 60.0:
            out.loc[i, "visible"] = 0
            masques_hors_zone += 1
        else:
            prev_i = i

    # Masque les micro-clusters isolés totalement hors des limites x du terrain
    # (ex. balle tenue par le ramasseur : quelques frames hors des Doubles ±1 m,
    # entourées de trous de suivi)
    if H_px2m is not None:
        vis_frames = out.loc[out["visible"] == 1, "frame"].sort_values().to_numpy()
        if len(vis_frames):
            coup = np.where(np.diff(vis_frames) > 5)[0] + 1
            for cl in np.split(np.arange(len(vis_frames)), coup):
                if len(cl) > 6:
                    continue
                idx_cl = out.index[(out["visible"] == 1)
                                   & out["frame"].isin(vis_frames[cl])]
                pts = out.loc[idx_cl, ["x", "y"]].values.astype(np.float32).reshape(-1, 1, 2)
                m = cv2.perspectiveTransform(pts, H_px2m).reshape(-1, 2)
                if ((m[:, 0] > 12.0) | (m[:, 0] < -1.5)).all():
                    out.loc[idx_cl, "visible"] = 0
                    masques_hors_zone += len(idx_cl)

    if max_trou_interp > 0:
        out = interpoler_trous(out, max_trou=max_trou_interp)

    if retourner_stats:
        return out, {
            "masques_saut": masques_saut,
            "masques_hors_zone": masques_hors_zone,
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filtrage des détections aberrantes de balle.")
    parser.add_argument("csv_in", help="Chemin du CSV brut (ex: ts2_ball.csv)")
    parser.add_argument("--court", default=None, help="Chemin optionnel vers court.json")
    parser.add_argument("--out", default=None, help="Chemin optionnel pour sauvegarder le CSV filtré")
    parser.add_argument("--v-max", type=float, default=140.0, help="Vitesse max en px/frame")
    args = parser.parse_args()

    df_raw = pd.read_csv(args.csv_in)
    H = charger_homographie_court(args.court)
    df_clean, stats = filtrer_balles(df_raw, H_px2m=H, v_max_px=args.v_max, retourner_stats=True)

    avant_vis = int((df_raw["visible"] == 1).sum())
    apres_vis = int((df_clean["visible"] == 1).sum())
    print(f"Visibles avant : {avant_vis} | après : {apres_vis} | stats : {stats}")

    if args.out:
        df_clean.to_csv(args.out, index=False)
        print(f"Sauvegardé dans : {args.out}")