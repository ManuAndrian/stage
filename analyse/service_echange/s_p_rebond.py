"""
correctif_rebond.py : deux correctifs pour service.py (verdict faussé par un faux rebond).

  retirer_doublons(df)   : retire les images vidéo dupliquées (elles fabriquent de faux sauts de vitesse)
  pic_sol_proche(...)    : trouve le vrai contact au sol (maximum local de y) pour un service côté proche
"""
import numpy as np

def retirer_doublons(df, ratio=0.25, pas_min_px=8.0):
    """Retire les points qui sont des IMAGES VIDÉO DUPLIQUÉES (conversion de cadence : une image
    sur 3 à 6 est la copie de la précédente). Signature : déplacement quasi nul entre deux images
    consécutives alors que la balle avance vite juste avant ET juste après. Ces pas nuls fabriquent
    de fausses variations de vitesse (ex. vy -4 puis -59) qui imitent un rebond ou une frappe."""
    if df is None or len(df) < 4 or "visible" not in df.columns:
        return df
    d = df.sort_values("frame")
    vis = d[d["visible"] == 1]
    if len(vis) < 4:
        return df
    f = vis["frame"].to_numpy(float)
    x = vis["x"].to_numpy(float)
    y = vis["y"].to_numpy(float)
    dt = np.diff(f)
    pas = np.hypot(np.diff(x), np.diff(y))
    drop = np.zeros(len(vis), dtype=bool)
    for i in range(2, len(vis) - 1):
        if dt[i - 1] != 1 or dt[i - 2] > 2 or dt[i] > 2:
            continue
        m = min(pas[i - 2] / dt[i - 2], pas[i] / dt[i])      # vitesse avant / après (px par image)
        if m >= pas_min_px and pas[i - 1] < ratio * m:
            drop[i] = True
    return d.drop(vis.index[drop])


def pic_sol_proche(df_balle, f_impact, max_fenetre=35, delai_min=6, montee_min_px=12.0, court=None, debug=None):
    """Service côté PROCHE : le contact au sol est le premier maximum local de y (point le plus bas
    dans l'image) après l'impact, suivi d'une remontée nette. Contrairement à un « saut de vy », il ne
    dépend pas de la vitesse : une balle rapide et plate a un pic minuscule (quelques px) mais net."""
    d = df_balle[(df_balle["visible"] == 1) & (df_balle["frame"] > f_impact - 3)
                 & (df_balle["frame"] <= f_impact + max_fenetre)]
    if "source" in d.columns:
        d = d[d["source"] != "interp"]
    d = d.sort_values("frame")
    f, x, y = (d[c].to_numpy(float) for c in ("frame", "x", "y"))
    if debug is not None:
        debug.append(f"pic_sol : {len(d)} points visibles entre f{f_impact - 3} et f{f_impact + max_fenetre} "
                     f"(frames {[int(v) for v in f]})")

    def refus(i, raison):
        if debug is not None:
            debug.append(f"  f{int(f[i])} refusé : {raison}")

    for i in range(2, len(d) - 2):
        if f[i] < f_impact + delai_min:
            continue
        if f[i + 1] - f[i] > 3 or f[i] - f[i - 1] > 3:
            refus(i, "trou de détection > 3 images autour")      # on ne juge pas
            continue
        if not (y[i] >= y[i - 1] and y[i] >= y[i - 2] and y[i] > y[i + 1] and y[i] > y[i + 2]):
            continue                                              # pas un maximum local : pas listé
        if y[i] - y[i + 1:i + 4].min() < montee_min_px:
            refus(i, f"maximum local mais remontée {y[i] - y[i + 1:i + 4].min():.0f} px < {montee_min_px}")
            continue
        if court is not None:
            try:
                ym = float(court.pixel_to_court([[x[i], y[i]]])[0][1])
            except Exception:
                ym = None
            if ym is not None and ym > 11.885 - 1.0:   # Y_FILET - 1 : doit être dans le camp adverse
                refus(i, f"ym={ym:.2f} m : pas dans le camp adverse")
                continue
        return {"frame_rebond": int(f[i]), "x_rebond": round(float(x[i]), 1),
                "y_rebond": round(float(y[i]), 1), "pic_sol": True}
    if debug is not None:
        debug.append("pic_sol : aucun contact au sol trouvé")
    return None