"""
Compare une ou plusieurs sorties de détection de balle à la vérité terrain
annotée à la main (annotate_ball.py), séparément côté loin et côté proche.

Exemple :
  python compare_ball.py --gt gt_video7.csv ^
      --pred brut025=test_13s_start0/video7_ball.csv ^
             nettoye=test_13s_start0/video7_ball_clean.csv ^
             brut050=test_13s_thr05/video7_ball.csv ^
      --tol 10 --y-split 360

Seules les images annotées sont comparées.

Définitions (pour une image annotée) :
  - "OK"         : balle visible dans la vérité ET détection à moins de --tol px
  - "ratée"      : balle visible dans la vérité ET aucune détection
  - "mal placée" : balle visible dans la vérité ET détection plus loin que --tol
  - "fausse"     : balle ABSENTE dans la vérité ET une détection existe
  rappel    = OK / (images où la balle est visible)       -> "combien de balles retrouvées"
  précision = OK / (images avec une détection)            -> "quand on détecte, est-ce juste"
Zone : côté loin si y < --y-split, sinon côté proche. Le y de la vérité
décide quand la balle est visible ; sinon on utilise le y de la détection.
"""
import argparse
import os

import numpy as np
import pandas as pd


def load_gt(path):
    gt = pd.read_csv(path).drop_duplicates("frame", keep="last").set_index("frame")
    gt["visible"] = gt["visible"].astype(int)
    return gt.sort_index()


def load_pred(path):
    df = pd.read_csv(path)
    vis = (df["visible"] == 1) & df["x"].notna() & df["y"].notna()
    out = pd.DataFrame({"frame": df["frame"], "x": df["x"], "y": df["y"], "vis": vis})
    out["interp"] = (df["source"] == "interp") if "source" in df.columns else False
    return out.drop_duplicates("frame", keep="last").set_index("frame")


def evaluate(gt, pred, tol, y_split):
    frames = gt.index
    missing = int((~frames.isin(pred.index)).sum())
    p = pred.reindex(frames)
    p["vis"] = p["vis"].fillna(False).astype(bool)
    p["interp"] = p["interp"].fillna(False).astype(bool)

    g_vis = (gt["visible"] == 1).values
    p_vis = p["vis"].values
    dist = np.hypot(p["x"].values - gt["x"].values, p["y"].values - gt["y"].values)
    ok_pos = np.nan_to_num(dist, nan=np.inf) <= tol

    tp = g_vis & p_vis & ok_pos
    miss = g_vis & ~p_vis
    wrong = g_vis & p_vis & ~ok_pos
    fake = ~g_vis & p_vis
    interp = p["interp"].values

    ref_y = np.where(g_vis, gt["y"].values, p["y"].values)
    far = ref_y < y_split          # NaN -> False (sans effet : aucune balle ni détection)
    near = ref_y >= y_split
    zones = {"loin": far, "proche": near, "toutes": np.ones(len(frames), dtype=bool)}

    rows = []
    for name, z in zones.items():
        n_gt = int((g_vis & z).sum())
        n_pred = int((p_vis & z).sum())
        n_tp = int((tp & z).sum())
        err = dist[tp & z]
        rows.append({
            "zone": name,
            "images_balle_visible": n_gt,
            "detections": n_pred,
            "OK": n_tp,
            "ratees": int((miss & z).sum()),
            "mal_placees": int((wrong & z).sum()),
            "fausses_balle_absente": int((fake & z).sum()),
            "rappel_%": round(100 * n_tp / n_gt, 1) if n_gt else np.nan,
            "precision_%": round(100 * n_tp / n_pred, 1) if n_pred else np.nan,
            "erreur_mediane_px": round(float(np.median(err)), 1) if len(err) else np.nan,
            "interp_total": int((p_vis & interp & z).sum()),
            "interp_OK": int((tp & interp & z).sum()),
        })
    return pd.DataFrame(rows), missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="CSV de annotate_ball.py")
    ap.add_argument("--pred", required=True, nargs="+",
                    help="un ou plusieurs NOM=chemin.csv (ou juste chemin.csv)")
    ap.add_argument("--tol", type=float, default=10.0,
                    help="distance max (px vidéo) pour compter une détection comme juste")
    ap.add_argument("--y-split", type=float, default=360.0,
                    help="y qui sépare loin (en haut de l'image) et proche (en bas)")
    ap.add_argument("--out", default="comparaison.csv")
    args = ap.parse_args()

    gt = load_gt(args.gt)
    n_vis = int((gt["visible"] == 1).sum())
    print(f"Vérité terrain : {len(gt)} images annotées, {n_vis} avec balle visible, "
          f"{len(gt) - n_vis} sans balle.")
    print(f"Tolérance : {args.tol:g} px | séparation loin/proche : y = {args.y_split:g}\n")

    # taille d'échantillon par zone (même pour toutes les prédictions)
    gy = gt.loc[gt["visible"] == 1, "y"]
    n_far, n_near = int((gy < args.y_split).sum()), int((gy >= args.y_split).sum())
    print(f"Balles annotées : {n_far} côté loin, {n_near} côté proche.")
    for nm, n in (("loin", n_far), ("proche", n_near)):
        if n < 30:
            print(f"  Attention : seulement {n} images côté {nm} : trop peu pour conclure "
                  f"avec confiance (viser 30 ou plus).")
    print()

    all_rows = []
    for item in args.pred:
        if "=" in item:
            name, path = item.split("=", 1)
        else:
            name, path = os.path.splitext(os.path.basename(item))[0], item
        pred = load_pred(path)
        res, missing = evaluate(gt, pred, args.tol, args.y_split)
        print(f"=== {name}  ({path}) ===")
        if missing:
            print(f"  Attention : {missing} images annotées absentes de ce CSV "
                  f"(comptées comme non détectées).")
        print(res.to_string(index=False))
        print()
        res.insert(0, "version", name)
        all_rows.append(res)

    pd.concat(all_rows).to_csv(args.out, index=False)
    print(f"Tableau enregistré : {args.out}")


if __name__ == "__main__":
    main()