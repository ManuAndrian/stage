import argparse
import sys
import numpy as np
import pandas as pd

try:
    from .court import COULOIR, Court, LARGEUR_DOUBLE, Y_FILET, Y_SERVICE
    from .balle import Balle
    from .filtrer_ball import charger_homographie_court, filtrer_balles
except ImportError:
    from court import COULOIR, Court, LARGEUR_DOUBLE, Y_FILET, Y_SERVICE
    from balle import Balle
    from filtrer_ball import charger_homographie_court, filtrer_balles

MARGE_DEFAUT_M = 0.35               # tolérance en mètres pour le verdict faute de service
MAX_FENETRE_REBOND_DEFAUT = 35      # frames max après l'impact pour trouver le rebond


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


def _a_sommet_ou_montee_lancer(vis, start_idx, end_idx, min_amp=8.0, max_amp=110.0):
    """Vérifie une montée vers le haut (y diminue) ou un sommet haut, sans chute d'échange."""
    if end_idx <= start_idx:
        return False
    ys = vis.loc[start_idx:end_idx, "y"].astype(float).values
    min_y = float(np.min(ys))
    max_y = float(np.max(ys))
    if (max_y - min_y) > max_amp:
        return False
    idx_min = int(np.argmin(ys))
    montee_initiale = (ys[0] - min_y) >= min_amp
    sommet_lancer = (0 < idx_min < len(ys) - 1) and ((max_y - min_y) >= min_amp) and (ys[-1] <= ys[0] + 15.0)
    return montee_initiale or sommet_lancer


def _est_lancer_calme_lointain(vis, idx_sommet, hauteur_frame=1080.0):
    """Vérifie un lancer calme dans le tiers supérieur d'un cadre 1080p."""
    y_i = float(vis.loc[idx_sommet, "y"])
    if y_i >= hauteur_frame * 0.22:
        return False
    lo = max(0, idx_sommet - 6)
    hi = min(len(vis) - 1, idx_sommet + 6)
    sub = vis.loc[lo:hi]
    if len(sub) < 2:
        return False
    calmes = sub[
        (sub["y"] <= y_i + 65.0)
        & (sub["dt"].isna() | (sub["dt"] > 3) | (sub["vx"].abs() < 8.0))
    ]
    if len(calmes) < 2:
        return False
    # Exclut un apex d'échange venu rapidement du bas
    if lo > 0:
        prev_dt = float(vis.loc[lo, "dt"]) if pd.notna(vis.loc[lo, "dt"]) else 99.0
        prev_y = float(vis.loc[lo, "y"])
        if prev_dt <= 3 and (prev_y - y_i) > 120.0:
            return False
    ys = calmes["y"].astype(float).values
    return (ys[0] - np.min(ys) >= 4.0) or (np.max(ys) - np.min(ys) <= 25.0)


def _a_rebond_recemment(vis, idx_sommet, fenetre=55, chute_min=60.0, hauteur_frame=1080.0):
    """Vrai si la balle a fait un rebond (chute puis remontée) dans les `fenetre` frames
    avant le sommet : signature d'un lob ou d'un échange, pas d'un lancer de service."""
    f_sommet = int(vis.loc[idx_sommet, "frame"])
    av = vis[(vis["frame"] >= f_sommet - fenetre) & (vis["frame"] <= f_sommet)]
    if len(av) < 6:
        return False
    frames = av["frame"].astype(int).values
    xs = av["x"].astype(float).values
    ys = av["y"].astype(float).values
    vys = av["vy"].astype(float).values
    for k in range(1, len(av) - 1):
        dt1 = frames[k] - frames[k - 1]
        dt2 = frames[k + 1] - frames[k]
        saut1 = np.hypot(xs[k] - xs[k - 1], ys[k] - ys[k - 1])
        saut2 = np.hypot(xs[k + 1] - xs[k], ys[k + 1] - ys[k])
        if dt1 > 3 or dt2 > 3 or saut1 > 300.0 or saut2 > 300.0:
            continue
        if pd.isna(vys[k - 1]) or pd.isna(vys[k]):
            continue
        # la balle tombait (vy>0) puis repart vers le haut (vy<0) : rebond au sol
        if vys[k - 1] >= 8.0 and vys[k] <= -8.0:
            chute = ys[k - 1] - ys[max(0, k - 6)]
            if chute >= chute_min and ys[k] > 0.45 * hauteur_frame:
                return True
    return False


def enrichir_avec_joueurs(services, df_joueurs, centre_xm=5.485, centre_px=None):
    """Associe chaque service détecté au joueur serveur et déduit son côté gauche/droite."""
    if df_joueurs is None or df_joueurs.empty or not services:
        return services

    dj = df_joueurs.copy()
    dj["cx_px"] = (dj["x1"].astype(float) + dj["x2"].astype(float)) / 2.0
    dj["cy_px"] = (dj["y1"].astype(float) + dj["y2"].astype(float)) / 2.0

    for s in services:
        f_ref = s["frame_toss"]
        sub = dj[(dj["frame_csv"] - f_ref).abs() <= 6].copy()
        if sub.empty:
            continue

        sub["diff_f"] = (sub["frame_csv"] - f_ref).abs()
        sub["dist_px"] = np.hypot(sub["cx_px"] - s["x"], sub["cy_px"] - s["y"])

        if s["cote"] == "lointain":
            camp = sub[sub["y_m"] < 12.0]
        else:
            camp = sub[sub["y_m"] >= 12.0]

        pool = camp if not camp.empty else sub
        pool = pool.sort_values(["dist_px", "diff_f"])
        best = pool.iloc[0]

        xm = float(best["x_m"])
        cx = float(best["cx_px"])
        s["serveur"] = str(best["joueur"])
        s["serveur_frame"] = int(best["frame_csv"])
        s["serveur_xm"] = round(xm, 3)
        s["serveur_cx"] = round(cx, 1)
        s["cote_xm"] = "gauche" if xm < centre_xm else "droite"
        if centre_px is not None:
            s["cote_px"] = "gauche" if cx < centre_px else "droite"

    return services


def _vx_moyen(xs, frames, a, b):
    """Vitesse horizontale moyenne (px/image) entre les indices a et b."""
    if a < 0 or b >= len(xs) or frames[b] == frames[a]:
        return None
    return (xs[b] - xs[a]) / (frames[b] - frames[a])


def _est_contact_filet(xs, frames, k, ratio_max=0.25, vx_min=6.0):
    """Au filet, la balle perd sa vitesse latérale ; au sol, elle la garde."""
    vx_av = _vx_moyen(xs, frames, max(0, k - 3), k)
    vx_ap = _vx_moyen(xs, frames, k, min(len(xs) - 1, k + 3))
    if vx_av is None or vx_ap is None:
        return False
    return abs(vx_av) >= vx_min and abs(vx_ap) <= ratio_max * abs(vx_av)


def _rebond_service_proche(vis, f_impact, saut_vy_min=20.0, vy_apres_max=-20.0,
                           flip_vy_min=8.0, delai_min=3, trou_max=6, lissage=0):
    """Service côté proche. Deux signatures de rebond :
       - saut : vy passe brusquement à très négatif (balle qui repart vers le haut)
       - retournement : la balle descendait (vy > 0) puis remonte (vy < 0), cas d'après un let
       Un candidat où la vitesse latérale s'effondre est un contact avec le filet : on l'écarte.
       lissage : demi-fenêtre (en images) pour estimer la pente de y autour du candidat (0 = désactivé)."""
    frames = vis["frame"].astype(int).values
    xs = vis["x"].astype(float).values
    ys = vis["y"].astype(float).values
    filet = None
    for k in range(1, len(vis) - 1):
        dt_av = frames[k] - frames[k - 1]
        dt_ap = frames[k + 1] - frames[k]
        if dt_av > trou_max or dt_ap > trou_max:
            break
        if frames[k] < f_impact + delai_min:
            continue
        vy_av = (ys[k] - ys[k - 1]) / dt_av
        vy_ap = (ys[k + 1] - ys[k]) / dt_ap
        saut = vy_ap <= vy_apres_max and (vy_av - vy_ap) >= saut_vy_min
        saut_lisse = False
        if lissage:
            a, b = max(0, k - lissage), min(len(vis) - 1, k + lissage)
            if a < k < b:
                vy_av_l = (ys[k] - ys[a]) / (frames[k] - frames[a])
                vy_ap_l = (ys[b] - ys[k]) / (frames[b] - frames[k])
                saut_lisse = (vy_ap_l <= vy_apres_max and (vy_av_l - vy_ap_l) >= saut_vy_min
                              and vy_av_l > -8.0)
        retournement = vy_av >= flip_vy_min and vy_ap <= -flip_vy_min
        if not (saut or saut_lisse or retournement):
            continue
        if _est_contact_filet(xs, frames, k):
            filet = int(frames[k])
            continue
        return {"frame_rebond": int(frames[k]),
                "x_rebond": round(float(xs[k]), 1),
                "y_rebond": round(float(ys[k]), 1),
                "contact_filet": filet}
    return None


def _rebond_proche(vis, f_impact):
    """D'abord le saut net ; puis le saut étalé ; enfin un passage souple pour rebond lointain amorti."""
    return (
        _rebond_service_proche(vis, f_impact, lissage=0)
        or _rebond_service_proche(vis, f_impact, lissage=3)
        or _rebond_service_proche(
            vis,
            f_impact,
            saut_vy_min=14.0,
            vy_apres_max=-15.0,
            flip_vy_min=6.5,
            lissage=2,
        )
    )


def _frappe_adverse(xs, frames, k, vx_min=8.0):
    """Vrai si x change de sens autour de k : c'est une frappe, pas un rebond."""
    a, b = max(0, k - 2), min(len(xs) - 1, k + 2)
    if frames[k] == frames[a] or frames[b] == frames[k]:
        return False
    vx_av = (xs[k] - xs[a]) / (frames[k] - frames[a])
    vx_ap = (xs[b] - xs[k]) / (frames[b] - frames[k])
    return vx_av * vx_ap < 0 and min(abs(vx_av), abs(vx_ap)) >= vx_min
    

def _rebond_service_lointain(vis, f_impact, v_min=18.0, ratio_frein=0.4, dist_min=35.0,
                             amp_min=15.0, delai_min=3, trou_max=6):
    """Service côté lointain (y augmente vers la caméra). Deux signatures de rebond :
       A) freinage net : la balle descendait vite, ralentit à k et ne réaccélère pas immédiatement
       B) pic de y suivi d'une vraie remontée
       Un candidat où x change de sens est une frappe du relanceur : on l'écarte."""
    frames = vis["frame"].astype(int).values
    xs = vis["x"].astype(float).values
    ys = vis["y"].astype(float).values
    n = len(vis)

    for k in range(2, n - 1):
        if frames[k] < f_impact + delai_min:
            continue
        dt_prev = frames[k - 1] - frames[k - 2]
        dt_av = frames[k] - frames[k - 1]
        dt_ap = frames[k + 1] - frames[k]
        if dt_prev > trou_max or dt_av > trou_max or dt_ap > trou_max:
            continue
        if _frappe_adverse(xs, frames, k):
            continue

        v_avant = (ys[k - 1] - ys[k - 2]) / dt_prev
        v_pas = (ys[k] - ys[k - 1]) / dt_av
        v_suiv = (ys[k + 1] - ys[k]) / dt_ap

        freinage = (
            v_avant >= v_min
            and v_pas <= ratio_frein * v_avant
            and v_suiv <= max(ratio_frein * v_avant, 18.0)
            and (ys[k] - ys[0]) > dist_min
        )
        if freinage and (k + 2) < n and (frames[k + 2] - frames[k]) <= trou_max:
            v_2 = (ys[k + 2] - ys[k]) / (frames[k + 2] - frames[k])
            if v_2 > 1.15 * v_avant and v_2 > 50.0:
                freinage = False

        pic = False
        if ys[k] >= ys[k - 1] and ys[k] >= ys[k + 1]:
            avant = ys[k] - ys[max(0, k - 3)]
            apres = ys[k] - ys[k + 1:k + 4].min()
            pic = avant >= amp_min and apres >= amp_min

        if freinage or pic:
            return {
                "frame_rebond": int(frames[k]),
                "x_rebond": round(float(xs[k]), 1),
                "y_rebond": round(float(ys[k]), 1),
            }
    return None

def _premier_rebond_balle(df_balle, f_impact, max_fenetre, delai_min=3):
    """Premier rebond détecté par Balle.detecter_rebonds dans la fenêtre après l'impact.
    Retourne le même format que les helpers _rebond_* ou None."""
    vis = df_balle[(df_balle["visible"] == 1)
                   & (df_balle["frame"] > f_impact)
                   & (df_balle["frame"] <= f_impact + max_fenetre)] \
        .sort_values("frame")
    if len(vis) < 7:
        return None
    balle = Balle(vis["frame"].astype(int).values,
                  vis["x"].astype(float).values,
                  vis["y"].astype(float).values)
    for r in balle.detecter_rebonds():
        if r.get("type") != "rebond":
            continue
        f_r = r["frame"]
        if f_r <= f_impact + delai_min or f_r > f_impact + max_fenetre:
            continue
        return {
            "frame_rebond": int(round(f_r)),
            "x_rebond": round(float(r["x"]), 1),
            "y_rebond": round(float(r["y"]), 1),
        }
    return None


def trouver_premier_rebond(df_balle, f_impact, cote="lointain", max_fenetre=MAX_FENETRE_REBOND_DEFAUT):
    """Repère le premier rebond visible après frame_impact_approx selon le camp du serveur.
    Balle.detecter_rebonds en primaire ; helpers spécifiques service en fallback."""
    vis = df_balle[
        (df_balle["visible"] == 1)
        & (df_balle["frame"] > f_impact)
        & (df_balle["frame"] <= f_impact + max_fenetre)
    ].sort_values("frame").reset_index(drop=True)
    if len(vis) < 3:
        return None

    reb = _premier_rebond_balle(df_balle, f_impact, max_fenetre)
    if reb:
        return reb

    if cote == "proche":
        return _rebond_proche(vis, f_impact)
    if cote == "lointain":
        return _rebond_service_lointain(vis, f_impact)
    return None


def _y_filet_px(court, x_px):
    """Hauteur (y en pixels) de la ligne du filet au sol, à l'abscisse x_px."""
    (xa, ya), (xb, yb) = court.court_to_pixel([(0.0, Y_FILET), (LARGEUR_DOUBLE, Y_FILET)])
    return float(ya + (x_px - xa) * (yb - ya) / (xb - xa))


def _vx_mediane_apres(xs, frames, k, nb_pas=3):
    """Médiane des vitesses horizontales pas-à-pas juste après l'indice k."""
    vitesses = []
    fin = min(len(xs) - 1, k + nb_pas)
    for idx in range(k, fin):
        dt = frames[idx + 1] - frames[idx]
        if dt > 0:
            vitesses.append(abs((xs[idx + 1] - xs[idx]) / dt))
    return float(np.median(vitesses)) if vitesses else None


def detecter_contact_filet(vis, court, f_impact, cote_serveur,
                           bande_haut_px=110.0, bande_bas_px=25.0,
                           vx_min=6.0, ratio_vx=0.25, retour_min=3.0, trou_max=6):
    """Cherche un contact avec le filet après le service.
    Retourne {"frame_filet", "type"} ou None.
      type = "filet_passe"         : la balle passe de l'autre côté (vx s'effondre)
      type = "filet_dans_son_camp"  : la balle repart vers le serveur (faute)
    vis = points visibles de la balle après l'impact, triés par frame."""
    frames = vis["frame"].astype(int).values
    xs = vis["x"].astype(float).values
    ys = vis["y"].astype(float).values
    sens = -1.0 if cote_serveur == "proche" else 1.0   # sens de y vers l'adversaire

    for k in range(3, len(vis) - 3):
        if frames[k] <= f_impact or frames[k + 3] - frames[k - 3] > 2 * trou_max:
            continue
        y_net = _y_filet_px(court, xs[k])
        if not (y_net - bande_haut_px <= ys[k] <= y_net + bande_bas_px):
            continue                                    # pas dans la bande du filet

        dt_av = frames[k] - frames[k - 3]
        dt_ap = frames[k + 3] - frames[k]
        vx_av = (xs[k] - xs[k - 3]) / dt_av
        vx_ap_global = (xs[k + 3] - xs[k]) / dt_ap
        vx_ap_med = _vx_mediane_apres(xs, frames, k, nb_pas=3)
        dy_av, dy_ap = (ys[k] - ys[k - 3]) / dt_av, (ys[k + 3] - ys[k]) / dt_ap

        retour = dy_av * sens > 0 and dy_ap * sens < -retour_min
        vx_tue = (
            abs(vx_av) >= vx_min
            and abs(vx_ap_global) <= ratio_vx * abs(vx_av)
            and vx_ap_med is not None
            and vx_ap_med <= ratio_vx * abs(vx_av)
        )

        if retour:
            # La balle a-t-elle quand même traversé vers le camp adverse ?
            # Si oui dans les ~8 images suivantes, ce n'est pas un filet_dans_son_camp.
            y_net_k = y_net
            traverse = False
            for j in range(k + 1, min(len(vis), k + 9)):
                if frames[j] - frames[k] > 10:
                    break
                if (ys[j] - y_net_k) * sens > 20.0:
                    traverse = True
                    break
            if traverse:
                continue
            fin = min(len(vis), k + 7)
            if fin > k + 1 and frames[fin - 1] > frames[k]:
                dy_suite = (ys[fin - 1] - ys[k]) / (frames[fin - 1] - frames[k])
                # Si la balle repart vers l'adversaire (dy_suite * sens > 2.0)
                # ou ne continue pas vraiment vers le serveur (dy_suite * sens >= -2.0),
                # ce n'est pas un retour dans le camp du serveur.
                if dy_suite * sens >= -2.0:
                    continue
            return {"frame_filet": int(frames[k]), "type": "filet_dans_son_camp"}
        if vx_tue:
            return {"frame_filet": int(frames[k]), "type": "filet_passe"}
    return None


def evaluer_faute_rectangle(service, rebond, court: Court, marge_m=0.0):
    """
    Évalue une faute de service si le premier rebond n'est pas dans le rectangle
    de service diagonalement opposé au côté du serveur.
    """
    cote_serveur = service.get("cote_xm") or service.get("cote_px")
    if cote_serveur == "gauche":
        cote_cible = "droite"
    elif cote_serveur == "droite":
        cote_cible = "gauche"
    else:
        cote_cible = None

    if rebond is None or court is None:
        return {
            "faute": None,
            "type_faute": None,
            "cote_cible": cote_cible,
            "detail_faute": "rebond_non_detecte" if rebond is None else "court_non_charge",
        }

    xm, ym = court.pixel_to_court([[float(rebond["x_rebond"]), float(rebond["y_rebond"])]])[0]
    xm, ym = float(xm), float(ym)

    xc = LARGEUR_DOUBLE / 2.0                  # 5.485 m
    x_simple_min = COULOIR                      # 1.37 m
    x_simple_max = LARGEUR_DOUBLE - COULOIR     # 9.60 m

    camp_serveur = service.get("cote")
    if camp_serveur == "lointain":
        y_min_cible, y_max_cible = Y_FILET, Y_FILET + Y_SERVICE          # [11.885, 18.285]
    elif camp_serveur == "proche":
        y_min_cible, y_max_cible = Y_FILET - Y_SERVICE, Y_FILET          # [5.485, 11.885]
    else:
        y_min_cible, y_max_cible = Y_FILET - Y_SERVICE, Y_FILET + Y_SERVICE

    if cote_cible == "gauche":
        x_min_cible, x_max_cible = x_simple_min, xc
    elif cote_cible == "droite":
        x_min_cible, x_max_cible = xc, x_simple_max
    else:
        x_min_cible, x_max_cible = x_simple_min, x_simple_max

    dans_x = (x_min_cible - marge_m) <= xm <= (x_max_cible + marge_m)
    dans_y = (y_min_cible - marge_m) <= ym <= (y_max_cible + marge_m)

    if dans_x and dans_y:
        return {
            "faute": False,
            "type_faute": None,
            "cote_cible": cote_cible,
            "rebond_m": (round(xm, 2), round(ym, 2)),
            "detail_faute": f"ok_rectangle({cote_cible}, xm={xm:.2f}, ym={ym:.2f})",
        }

    raisons = []
    if not dans_x:
        raisons.append(f"hors_x(xm={xm:.2f}, cible=[{x_min_cible:.2f}, {x_max_cible:.2f}])")
    if not dans_y:
        raisons.append(f"hors_y(ym={ym:.2f}, cible=[{y_min_cible:.2f}, {y_max_cible:.2f}])")

    return {
        "faute": True,
        "type_faute": "faute_rectangle",
        "cote_cible": cote_cible,
        "rebond_m": (round(xm, 2), round(ym, 2)),
        "detail_faute": " + ".join(raisons),
    }


def attacher_fautes_rectangle(services, df_balle, court: Court, marge_m=0.0, max_fenetre=MAX_FENETRE_REBOND_DEFAUT):
    for s in services:
        f_imp = s["frame_impact_approx"]
        vis = df_balle[(df_balle["visible"] == 1) & (df_balle["frame"] > f_imp)
                       & (df_balle["frame"] <= f_imp + max_fenetre)] \
                .sort_values("frame").reset_index(drop=True)

        rebond = trouver_premier_rebond(df_balle, f_imp, cote=s["cote"], max_fenetre=max_fenetre)
        vis_filet = vis[vis["frame"] <= rebond["frame_rebond"]] if rebond else vis
        filet = detecter_contact_filet(vis_filet.reset_index(drop=True), court, f_imp, s["cote"])
        s["filet"], s["let"], s["rebond"] = filet, False, rebond

        if filet and filet["type"] == "filet_dans_son_camp":
            s.update({"rebond": None, "faute": True, "type_faute": "filet",
                      "detail_faute": f"filet_dans_son_camp_f{filet['frame_filet']}"})
            continue

        s.update(evaluer_faute_rectangle(s, rebond, court=court, marge_m=marge_m))

        if filet and filet["type"] == "filet_passe":
            if s["faute"] is False:
                s["let"] = True
                s["detail_faute"] = f"LET_filet_f{filet['frame_filet']} | {s['detail_faute']}"
            elif s["faute"] is True:
                s["detail_faute"] = f"filet_f{filet['frame_filet']} puis {s['detail_faute']}"
    return services


def _vient_de_tomber(vis, i, fenetre=20, chute_min=150.0):
    """Vrai si la balle venait de chuter vite juste avant le point i : échange en cours, pas un lancer."""
    f0 = int(vis.loc[i, "frame"])
    av = vis[(vis["frame"] >= f0 - fenetre) & (vis["frame"] < f0)]
    if len(av) < 2:
        return False
    ys = av["y"].astype(float).values
    return (ys[-1] - ys[0]) >= chute_min


def _est_balle_haute(vis, i, fenetre=30, montee_min=120.0):
    """Vrai si la balle vient de monter beaucoup juste avant le point i :
    balle haute (lob) ou échange en cours, pas un lancer."""
    f0 = int(vis.loc[i, "frame"])
    y0 = float(vis.loc[i, "y"])
    av = vis[(vis["frame"] >= f0 - fenetre) & (vis["frame"] <= f0)]
    return len(av) >= 3 and (float(av["y"].max()) - y0) >= montee_min


def _joueur_en_fond_de_court(
    df_joueurs,
    frame_toss,
    cote,
    ym_proche_min=21.5,
    ym_lointain_max=2.2,
    tolerance_frames=6,
):
    """Vérifie qu'au moins un joueur est placé près de sa ligne de fond au moment du service."""
    if df_joueurs is None or len(df_joueurs) == 0 or frame_toss is None:
        return True
    sub = df_joueurs[
        (df_joueurs["frame_csv"] >= frame_toss - tolerance_frames)
        & (df_joueurs["frame_csv"] <= frame_toss + tolerance_frames)
    ]
    if len(sub) == 0:
        return True
    for _, r in sub.iterrows():
        ym = float(r["y_m"])
        if cote == "proche" and ym >= ym_proche_min:
            return True
        if cote == "lointain" and ym <= ym_lointain_max:
            return True
    return False


def _est_un_echange_avant_impact(vis, idx_impact, fenetre_frames=25, amp_y_min=135.0):
    """Détecte si la balle était déjà en plein échange (grande course verticale) juste avant idx_impact."""
    f0 = int(vis.loc[idx_impact, "frame"])
    av = vis[(vis["frame"] >= f0 - fenetre_frames) & (vis["frame"] < f0)]
    if len(av) < 4:
        return False
    ys = av["y"].astype(float).values
    return float(np.max(ys) - np.min(ys)) >= amp_y_min


def _detecter_lancer_court_proche(vis, i, n, y_proche_lim, df_joueurs):
    """
    Secours côté proche pour un lancer court (5 à 9 points ascendants, montée >= 15 px),
    suivi d'une redescente calme puis d'un départ franc vers le camp adverse.
    """
    f_start = int(vis.loc[i, "frame"])
    y_start = float(vis.loc[i, "y"])
    if y_start < y_proche_lim:
        return None
    if _vient_de_tomber(vis, i):
        return None
    if not _joueur_en_fond_de_court(df_joueurs, f_start, "proche"):
        return None

    # 1. Phase ascendante (y diminue) avec déplacement horizontal maîtrisé
    apex_idx = i
    for k in range(i + 1, min(n, i + 14)):
        dt_k = vis.loc[k, "dt"]
        vx_k = vis.loc[k, "vx"]
        vy_k = vis.loc[k, "vy"]
        if pd.isna(dt_k) or dt_k > 3:
            break
        if pd.isna(vx_k) or abs(float(vx_k)) > 8.5:
            break
        if pd.notna(vy_k) and float(vy_k) > 2.5:
            break
        if float(vis.loc[k, "y"]) <= float(vis.loc[apex_idx, "y"]):
            apex_idx = k

    nb_montee = apex_idx - i + 1
    y_apex = float(vis.loc[apex_idx, "y"])
    f_apex = int(vis.loc[apex_idx, "frame"])
    montee_px = y_start - y_apex

    if nb_montee < 5 or montee_px < 15.0 or montee_px > 110.0:
        return None
    if abs(float(vis.loc[apex_idx, "x"]) - float(vis.loc[i, "x"])) > 35.0:
        return None

    # 2. Phase de redescente (y augmente) après l'apex, avant l'impact
    impact_idx = apex_idx
    for k in range(apex_idx + 1, min(n, apex_idx + 18)):
        dt_k = vis.loc[k, "dt"]
        vx_k = vis.loc[k, "vx"]
        vy_k = vis.loc[k, "vy"]
        if pd.isna(dt_k) or dt_k > 3:
            break
        if pd.isna(vx_k) or abs(float(vx_k)) > 8.5:
            break
        if pd.notna(vy_k) and float(vy_k) < -2.5:
            break
        impact_idx = k

    f_imp = int(vis.loc[impact_idx, "frame"])
    x_imp = float(vis.loc[impact_idx, "x"])
    y_imp = float(vis.loc[impact_idx, "y"])
    descente_px = y_imp - y_apex

    if descente_px < 10.0 or descente_px > 120.0:
        return None

    # 3. Départ franc vers le camp adverse (vy < -5, v >= 20) juste après impact_idx
    frappe_filet = False
    for m in range(impact_idx + 1, min(n, impact_idx + 15)):
        f_m = int(vis.loc[m, "frame"])
        if f_m - f_imp > 18:
            break
        dt_m = float(vis.loc[m, "dt"]) if pd.notna(vis.loc[m, "dt"]) else 99.0
        saut_m = float(np.hypot(vis.loc[m, "x"] - vis.loc[m - 1, "x"],
                                vis.loc[m, "y"] - vis.loc[m - 1, "y"]))
        if saut_m > 300.0:
            break
        vx_m = float(vis.loc[m, "vx"]) if pd.notna(vis.loc[m, "vx"]) else 0.0
        vy_m = float(vis.loc[m, "vy"]) if pd.notna(vis.loc[m, "vy"]) else 0.0
        v_m = float(vis.loc[m, "v"]) if pd.notna(vis.loc[m, "v"]) else 0.0

        if dt_m <= 3 and v_m >= 20.0 and (abs(vx_m) >= 12.0 or vy_m <= -9.5) and vy_m < -5.0:
            return {
                "cote": "proche",
                "frame_toss": f_apex,
                "frame_impact_approx": f_imp,
                "x": round(x_imp, 1),
                "y": round(y_imp, 1),
                "detail": (
                    f"lancer_court_f{f_start}..{f_apex}(+{montee_px:.1f}px)"
                    f"->imp_f{f_imp}->depart_f{f_m}(vx={vx_m:.1f},vy={vy_m:.1f})"
                ),
                "next_i": impact_idx,
            }

        # Frappes modérées (filet, amortie) : la balle n'est pas partie franc adversaire
        # mais il y a eu un lancer puis une frappe — c'est quand même un service.
        if dt_m <= 3 and v_m >= 11.0 and abs(vy_m) >= 4.0:
            frappe_filet = True

    if frappe_filet:
        return {
            "cote": "proche",
            "frame_toss": f_apex,
            "frame_impact_approx": f_imp,
            "x": round(x_imp, 1),
            "y": round(y_imp, 1),
            "detail": (
                f"lancer_court_f{f_start}..{f_apex}(+{montee_px:.1f}px)"
                f"->imp_f{f_imp}->frappe_filet"
            ),
            "next_i": impact_idx,
        }
    return None


def detecter_services_df(
    df,
    hauteur_frame=1080.0,
    min_pts_vert=10,
    df_joueurs=None,
    centre_xm=5.485,
    centre_px=None,
    court=None,
    marge_m=MARGE_DEFAUT_M,
    max_fenetre_rebond=MAX_FENETRE_REBOND_DEFAUT,
):
    vis = calculer_cinematique(df)
    if len(vis) < 4:
        return []

    y_lointain_lim = hauteur_frame * 0.22   # ~238 px en 1080p
    y_proche_lim = hauteur_frame * 0.35    # ~378 px en 1080p

    services = []
    n = len(vis)

    # 1. Service côté lointain : lancer calme en zone haute + plongée physique continue
    for i in range(n):
        f_i = int(vis.loc[i, "frame"])
        x_i = float(vis.loc[i, "x"])
        y_i = float(vis.loc[i, "y"])
        vy_i = float(vis.loc[i, "vy"]) if pd.notna(vis.loc[i, "vy"]) else 0.0
        if y_i < y_lointain_lim:
            if i > 0 and float(vis.loc[i - 1, "y"]) < y_i - 25.0 and vy_i > 20.0:
                continue
            if _est_balle_haute(vis, i):
                continue
            if not _est_lancer_calme_lointain(vis, i, hauteur_frame=hauteur_frame):
                continue
            if _a_rebond_recemment(vis, i):
                continue
            for j in range(i + 1, min(n, i + 35)):
                f_j = int(vis.loc[j, "frame"])
                if f_j - f_i > 35:
                    break
                dt_j = float(vis.loc[j, "dt"]) if pd.notna(vis.loc[j, "dt"]) else 99.0
                dx_j = float(vis.loc[j, "dx"]) if pd.notna(vis.loc[j, "dx"]) else 999.0
                y_j = float(vis.loc[j, "y"])
                vy_j = float(vis.loc[j, "vy"]) if pd.notna(vis.loc[j, "vy"]) else 0.0
                if dt_j <= 3 and abs(dx_j) < 120.0 and (y_j - y_i) >= 140.0 and vy_j > 15.0:
                    services.append({
                        "cote": "lointain",
                        "frame_toss": f_i,
                        "frame_impact_approx": f_j,
                        "x": round(x_i, 1),
                        "y": round(y_i, 1),
                        "detail": f"toss_lointain(y={y_i:.1f})->descente_f{f_j}(y={y_j:.1f},vy={vy_j:.1f})",
                    })
                    break

    # 2. Service côté proche : séquence quasi verticale + départ continu vers le camp adverse
    i = 0
    while i < n:
        f_start = int(vis.loc[i, "frame"])
        y_start = float(vis.loc[i, "y"])
        if y_start >= y_proche_lim:
            end_idx = i
            for k in range(i + 1, min(n, i + 28)):
                dt_k = vis.loc[k, "dt"]
                vx_k = vis.loc[k, "vx"]
                if pd.isna(dt_k) or dt_k > 4:
                    break
                if pd.isna(vx_k) or abs(float(vx_k)) > 8.5:
                    if k == i + 1:
                        continue
                    break
                end_idx = k

            nb_points_vert = end_idx - i + 1
            f_end = int(vis.loc[end_idx, "frame"])
            x_end = float(vis.loc[end_idx, "x"])
            y_end = float(vis.loc[end_idx, "y"])

            trouve_proche = False
            if (
                not _vient_de_tomber(vis, i)
                and _joueur_en_fond_de_court(df_joueurs, f_start, "proche")
                and abs(x_end - float(vis.loc[i, "x"])) <= 30.0
            ):
                a_montee = _a_sommet_ou_montee_lancer(vis, i, end_idx, min_amp=8.0, max_amp=110.0)
                if nb_points_vert >= min_pts_vert and (a_montee or i == 0):
                    for m in range(end_idx + 1, min(n, end_idx + 15)):
                        f_m = int(vis.loc[m, "frame"])
                        if f_m - f_end > 25:
                            break
                        dt_m = float(vis.loc[m, "dt"]) if pd.notna(vis.loc[m, "dt"]) else 99.0
                        saut_m = float(np.hypot(vis.loc[m, "x"] - vis.loc[m - 1, "x"],
                                                vis.loc[m, "y"] - vis.loc[m - 1, "y"]))
                        if saut_m > 300.0:
                            break
                        vx_m = float(vis.loc[m, "vx"]) if pd.notna(vis.loc[m, "vx"]) else 0.0
                        vy_m = float(vis.loc[m, "vy"]) if pd.notna(vis.loc[m, "vy"]) else 0.0
                        v_m = float(vis.loc[m, "v"]) if pd.notna(vis.loc[m, "v"]) else 0.0

                        if dt_m <= 3 and v_m >= 18.0 and (abs(vx_m) >= 11.0 or vy_m <= -9.5) and vy_m < -5.0:
                            services.append({
                                "cote": "proche",
                                "frame_toss": f_start,
                                "frame_impact_approx": f_end,
                                "x": round(x_end, 1),
                                "y": round(y_end, 1),
                                "detail": f"vert_f{f_start}..{f_end}({nb_points_vert}pts)->depart_f{f_m}(vx={vx_m:.1f},vy={vy_m:.1f})",
                            })
                            i = end_idx
                            trouve_proche = True
                            break

            if not trouve_proche:
                court_res = _detecter_lancer_court_proche(vis, i, n, y_proche_lim, df_joueurs)
                if court_res is not None:
                    next_i = court_res.pop("next_i")
                    services.append(court_res)
                    i = next_i
        i += 1

    services.sort(key=lambda s: s["frame_impact_approx"])
    filtres = []
    for s in services:
        if not filtres or (s["frame_impact_approx"] - filtres[-1]["frame_impact_approx"]) >= 60:
            filtres.append(s)

    if df_joueurs is not None:
        filtres = enrichir_avec_joueurs(filtres, df_joueurs, centre_xm=centre_xm, centre_px=centre_px)

    if court is not None:
        filtres = attacher_fautes_rectangle(
            filtres, df, court=court, marge_m=marge_m, max_fenetre=max_fenetre_rebond
        )

    return filtres


def main():
    parser = argparse.ArgumentParser(description="Test isolé de détection de services 1080p sur CSV balle + joueurs.")
    parser.add_argument("csv_files", nargs="+", help="Chemins vers un ou plusieurs fichiers *_ball.csv")
    parser.add_argument("--players-csv", type=str, default=None, help="Chemin vers un CSV joueurs (*_joueurs.csv)")
    parser.add_argument("--hauteur-frame", type=float, default=1080.0, help="Hauteur vidéo en pixels (défaut: 1080)")
    parser.add_argument("--centre-xm", type=float, default=5.485, help="Coordonnée x_m centrale du court")
    parser.add_argument("--centre-px", type=float, default=None, help="Coordonnée x centrale en pixels (optionnel)")
    parser.add_argument("--min-pts-vert", type=int, default=10)
    parser.add_argument("--court", type=str, default=None, help="Chemin vers court.json (active l'évaluation des fautes de service)")
    parser.add_argument("--marge", type=float, default=MARGE_DEFAUT_M, help="Marge en mètres pour le verdict faute")
    parser.add_argument("--max-fenetre-rebond", type=int, default=MAX_FENETRE_REBOND_DEFAUT, help="Images max après l'impact pour trouver le rebond")
    args = parser.parse_args()

    df_joueurs = pd.read_csv(args.players_csv) if args.players_csv else None
    court = Court.load(args.court) if args.court else None
    if court is None:
        print("ATTENTION : pas de --court, verdicts ok/FAUTE non évalués.")

    for path in args.csv_files:
        df = pd.read_csv(path)
        H_px2m = charger_homographie_court(args.court)
        df = filtrer_balles(df, H_px2m=H_px2m, v_max_px=140.0)
        res = detecter_services_df(
            df,
            hauteur_frame=args.hauteur_frame,
            min_pts_vert=args.min_pts_vert,
            df_joueurs=df_joueurs,
            centre_xm=args.centre_xm,
            centre_px=args.centre_px,
            court=court,
            marge_m=args.marge,
            max_fenetre_rebond=args.max_fenetre_rebond,
        )
        print(f"\n=== {path} ({len(res)} service(s) détecté(s)) ===")
        if not res:
            print("Aucun service détecté.")
            continue
        for r in res:
            if "faute" in r and r["faute"] is True:
                verdict = "FAUTE"
            elif "faute" in r and r["faute"] is False:
                verdict = "ok"
            elif "faute" in r:
                verdict = "?"
            else:
                verdict = "-"
            if r.get("let"):
                verdict = "LET"
            cible = r.get("cote_cible") or "-"
            serveur = r.get("serveur") or "-"
            let_info = ""
            if r.get("filet"):
                let_info = f" filet:{r['filet']['type']}@f{r['filet']['frame_filet']}"
            print(
                f"f{r['frame_impact_approx']:>4} | {r['cote']:<7} | srv={serveur} | "
                f"{verdict:<5} -> {cible:<6}{let_info} | {r['detail']}"
            )
            reb = r.get("rebond")
            print(f"        rebond: f{reb['frame_rebond'] if reb else '-'} "
                  f"px=({reb['x_rebond'] if reb else '-'}, {reb['y_rebond'] if reb else '-'}) "
                  f"m={r.get('rebond_m', '-')} | {r.get('detail_faute', '-')}")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Usage : python models\\test_service.py test\\test_service_ball.csv --centre-px 960")
    else:
        main()