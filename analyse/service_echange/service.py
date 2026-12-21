"""service.py — détection des services (ancrée sur le joueur) ET verdicts.

  - detecter_services_df_v2      : détection (apex au-dessus du serveur + impact)
  - enrichir_avec_joueurs        : serveur + côté gauche/droite
  - attacher_fautes_rectangle    : premier rebond, contact filet, faute / let
  - analyser_services_et_points  : numéro de service, double faute, ace, points

service_v2.py n'existe plus : tout est ici.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSE = Path(__file__).resolve().parent.parent
if str(ANALYSE) not in sys.path:
    sys.path.insert(0, str(ANALYSE))

import chemins  # noqa: F401  (ajoute la racine, models/ et les sous-dossiers à sys.path)

from models.court import COULOIR, Court, LARGEUR_DOUBLE, LONGUEUR, Y_FILET, Y_SERVICE
from models.balle import Balle

try:
    from .s_rebond_cacher import rebond_cache_par_filet, texte_rebond_cache
    from .s_p_rebond import pic_sol_proche, retirer_doublons
except ImportError:
    from s_rebond_cacher import rebond_cache_par_filet, texte_rebond_cache
    from s_p_rebond import pic_sol_proche, retirer_doublons

MARGE_DEFAUT_M = 0.10          # tolérance en mètres pour la faute de rectangle
MAX_FENETRE_REBOND_DEFAUT = 35 # frames max après l'impact pour trouver le 1er rebond
DELAI_FILET_MIN = 6            # images après l'impact : avant, un « contact filet » est impossible
                               # (la balle haute près du serveur a la même hauteur d'image que le filet)
RATIO_VITESSE_FILET = 0.6      # un vrai contact ralentit la balle : vitesse après <= 60 % de la vitesse avant
FPS_DEFAUT = 30.0              # cadence vidéo, pour convertir des images en secondes
V_MAX_APRES_FILET_M_S = 22.0   # une balle ralentie par le filet ne parcourt pas filet -> rebond plus vite
MARGE_LIMITE_M = 0.25          # verdict signalé « LIMITE » si le rebond est à moins de 25 cm d'une ligne

RATIO_EFFLEURE_MAX = 0.35   # v_après / v_avant (f1513 : 0.33 ; f860 : jamais < 0.49)
RATIO_QUEUE_MAX    = 0.50   # la balle doit RESTER lente dans la fenêtre suivante
V_AVANT_MIN_PX     = 12.0   # il faut une vraie vitesse avant pour parler de ralentissement
FEN_EFFLEURE       = 4      # taille des fenêtres, en images (pas en points)

# bornes plausibles de la projection au sol (mêmes valeurs que separation.py) :
# au-delà, c'est une balle haute/loin mal projetée, pas un contact au sol
Y_MIN_PLAUSIBLE_M = -4.5
Y_MAX_PLAUSIBLE_M = LONGUEUR + 1.5
X_MIN_PLAUSIBLE_M = -1.5
X_MAX_PLAUSIBLE_M = LARGEUR_DOUBLE + 1.5


# ---------------------------------------------------------------------------
# DÉTECTION des services, ANCRÉE SUR LE JOUEUR (ex service_v2.py)
#
# Idée : un service commence par un lancer, et le sommet du lancer (apex de la balle) est
# juste AU-DESSUS du serveur, quelques hauteurs de corps plus haut que sa tête. Un rebond,
# un coup de rallye ou une balle lointaine n'ont pas cette position relative au joueur.
# Toutes les mesures sont en HAUTEURS DE JOUEUR (boîte du joueur), donc sans pixels fixes.
#
# Un service = 4 conditions, toutes affichées dans le journal des rejets :
#   1. un apex de la balle (minimum local de y, avec montée avant et chute après) ;
#   2. un joueur près de sa ligne de fond au moment de l'apex ;
#   3. l'apex est au-dessus de ce joueur : écart latéral <= LAT_MAX, hauteur dans [HAUT_MIN, HAUT_MAX] ;
#   4. un impact suit : la balle accélère nettement dans les IMPACT_MAX_FRAMES images après l'apex.
#
# Point d'entrée : detecter_services_df_v2(df, df_joueurs, ...) (alias : detecter_services_df).
# ---------------------------------------------------------------------------

LAT_MAX = 0.30          # écart horizontal apex-joueur / hauteur du joueur (vrais lancers : <= 0.09)
HAUT_MIN = 0.40         # hauteur de l'apex au-dessus de la tête / hauteur du joueur (vrais : >= 0.80)
HAUT_MAX = 1.65        # (vrais observés : <= 1.57 ; un smash lointain peut simuler un apex à 1.77)
MONTEE_MIN = 0.30       # la balle monte d'au moins 0.30 hauteur de joueur avant l'apex
CHUTE_MIN = 0.10        # puis redescend d'au moins 0.10 hauteur de joueur
V_IMPACT = 0.08         # vitesse moyenne minimale après l'impact, en hauteurs de joueur par image
RATIO_IMPACT = 1.6      # côté lointain seulement : vitesse après >= 1.6 x vitesse avant
REVERS_AV = 2.0         # côté proche : vy moyen avant l'impact >= +2 px/img (la balle descend)
REVERS_AP = 4.0         # et vy moyen après <= -4 px/img (elle repart vers l'adversaire)
IMPACT_MAX_FRAMES = 30  # l'impact doit suivre l'apex dans ce délai
FOND_PROCHE_MIN_M = 19.8    # joueur à moins de ~4 m de sa ligne de fond (23.77 m / 0 m)
FOND_LOINTAIN_MAX_M = 4.0
FENETRE_APEX = 10       # l'apex est le minimum de y sur +-10 images


def _joueurs_par_nom(df_joueurs):
    out = {}
    if df_joueurs is None or len(df_joueurs) == 0:
        return out
    for nom, g in df_joueurs.groupby("joueur"):
        out[nom] = g.drop_duplicates("frame_csv").sort_values("frame_csv").reset_index(drop=True)
    return out


def _taille_debout(g, f):
    """(haut_de_tete, hauteur) du joueur debout, estimés sur [f-150, f+30] : percentile 60 du haut
    de boîte (le bras levé au service fait baisser y1, on veut la posture neutre) et médiane du bas."""
    w = g[(g["frame_csv"] >= f - 150) & (g["frame_csv"] <= f + 30)]
    if len(w) < 6:
        return None
    top = float(np.percentile(w["y1"], 60))
    bas = float(w["y2"].median())
    return (top, bas - top) if bas - top > 10 else None


def _joueur_au_fond(joueurs, f, x_balle, tol=6):
    """Joueur près d'une ligne de fond à l'image f. Retourne (nom, cote, cx, top, H, y_m) ou None.
    S'il y en a plusieurs du même côté, on garde celui dont le centre est le plus proche de la balle."""
    cand = []
    for nom, g in joueurs.items():
        w = g[(g["frame_csv"] >= f - tol) & (g["frame_csv"] <= f + tol)]
        if w.empty:
            continue
        r = w.iloc[(w["frame_csv"] - f).abs().argmin()]
        y_m = float(r["y_m"])
        if y_m >= FOND_PROCHE_MIN_M:
            cote = "proche"
        elif y_m <= FOND_LOINTAIN_MAX_M:
            cote = "lointain"
        else:
            continue
        ref = _taille_debout(g, f)
        if ref is None:
            continue
        cx = (float(r["x1"]) + float(r["x2"])) / 2.0
        cand.append((abs(cx - x_balle), nom, cote, cx, ref[0], ref[1], y_m))
    if not cand:
        return None
    cand.sort()
    return cand[0][1:]


def _apex(vis):
    """Indices des apex : minimum de y sur +-FENETRE_APEX images (premier d'un plateau)."""
    fr, ys = vis["frame"].to_numpy(), vis["y"].to_numpy(float)
    out = []
    for k in range(len(vis)):
        m = (fr >= fr[k] - FENETRE_APEX) & (fr <= fr[k] + FENETRE_APEX)
        if m.sum() < 4:
            continue
        mn = ys[m].min()
        if ys[k] <= mn and (not out or fr[k] - fr[out[-1]] > FENETRE_APEX or ys[k] < ys[out[-1]]):
            if out and fr[k] - fr[out[-1]] <= FENETRE_APEX:
                out[-1] = k
            else:
                out.append(k)
    return out


MIN_PAS_PX = 3.0         # pas plus petit = contact raquette ou jitter : ne mesure pas la vitesse de la balle


def _pas(vis, i0, i1):
    """Vitesses (px/image) et composantes entre points visibles consécutifs i0..i1, pas > 3 images ignorés."""
    fr, xs, ys = vis["frame"].to_numpy(), vis["x"].to_numpy(float), vis["y"].to_numpy(float)
    out = []
    for i in range(max(i0, 1), min(i1, len(vis) - 1) + 1):
        dt = fr[i] - fr[i - 1]
        if 0 < dt <= 3:
            dx, dy = xs[i] - xs[i - 1], ys[i] - ys[i - 1]
            if np.hypot(dx, dy) < MIN_PAS_PX:
                continue
            vx, vy = dx / dt, dy / dt
            out.append((i, float(np.hypot(vx, vy)), vx, vy))
    return out


def _impact(vis, k, H, cote):
    """Impact après l'apex k : la vitesse MOYENNE des 3 pas suivants dépasse V_IMPACT*H et RATIO_IMPACT fois
    celle des 3 pas précédents, et la balle part vers l'adversaire (côté proche : y diminue). Une moyenne,
    pas un point isolé : un pic de détection d'une seule image ne compte pas. Retourne l'indice du
    premier point du départ, ou None."""
    fr = vis["frame"].to_numpy()
    for m in range(k + 1, len(vis) - 2):
        if fr[m] - fr[k] > IMPACT_MAX_FRAMES:
            break
        apres = _pas(vis, m + 1, m + 3)
        avant = _pas(vis, m - 2, m)
        if len(apres) < 2 or not avant:
            continue
        v_a = float(np.mean([p[1] for p in apres]))
        v_b = float(np.median([p[1] for p in avant]))
        vy_a = float(np.mean([p[3] for p in apres]))
        vy_b = float(np.mean([p[3] for p in avant]))
        if v_a < V_IMPACT * H:
            continue
        if cote == "proche":
            # la balle DESCEND vers la raquette puis REPART vers le haut de l'image : renversement net.
            # (un pic isolé du tracker dans la descente ne renverse rien)
            if not (vy_b >= REVERS_AV and vy_a <= -REVERS_AP):
                continue
        else:
            # côté lointain, descente et départ vont dans le même sens (y augmente) : pas de renversement,
            # on exige donc une accélération nette (règle NON TESTÉE sur vos données : aucun service lointain)
            if vy_a <= 0 or v_a < RATIO_IMPACT * max(v_b, 1.0):
                continue
        n = m + 1
        if cote == "proche":                       # premier point dont le pas monte (y diminue)
            while n < len(vis) - 1 and _pas(vis, n, n) and _pas(vis, n, n)[0][3] >= 0:
                n += 1
        return n
    return None


TROU_IMPACT_MAX = 15     # images : trou max entre le lancer et la réapparition de la balle


def _impact_trou(vis, k, H, cote):
    """Impact masqué par un trou de tracking : après l'apex la balle disparaît puis
    réapparaît loin, déjà partie vers l'adversaire (forte vitesse + renversement de vy
    à travers le trou). La frappe est alors estimée au dernier point visible avant le trou.
    Retourne l'indice de ce point, ou None."""
    fr, xs, ys = vis["frame"].to_numpy(), vis["x"].to_numpy(float), vis["y"].to_numpy(float)
    for i in range(k + 1, len(vis) - 1):
        if fr[i] - fr[k] > IMPACT_MAX_FRAMES:
            break
        trou = fr[i + 1] - fr[i]
        if trou <= 3 or trou > TROU_IMPACT_MAX:
            continue
        dx, dy = xs[i + 1] - xs[i], ys[i + 1] - ys[i]
        v = float(np.hypot(dx, dy)) / trou
        vy = dy / trou
        if v < V_IMPACT * H:
            continue
        if cote == "proche" and vy <= -REVERS_AP:
            return i
        if cote == "lointain" and vy >= REVERS_AP:
            return i
    return None


def detecter_services_v2(df_balle, df_joueurs, journal=None, court=None):
    """Détection brute. `journal` (liste) reçoit, pour CHAQUE apex, la raison du rejet
    ou « service » : on voit tout de suite quelle condition bloque un vrai service."""
    df = df_balle
    if "source" in df.columns:
        df = df[df["source"] != "interp"]          # jamais de points interpolés pour détecter
    df = retirer_doublons(df)                      # images dupliquées = faux sauts de vitesse
    vis = df[df["visible"] == 1].sort_values("frame").reset_index(drop=True)
    joueurs = _joueurs_par_nom(df_joueurs)
    if len(vis) < 8 or not joueurs:
        return []

    fr, xs, ys = vis["frame"].to_numpy(), vis["x"].to_numpy(float), vis["y"].to_numpy(float)
    services = []

    def rejet(f, raison, **kw):
        if journal is not None:
            journal.append({"frame": int(f), "decision": "rejet", "raison": raison, **kw})

    for k in _apex(vis):
        f, x, y = int(fr[k]), float(xs[k]), float(ys[k])
        jr = _joueur_au_fond(joueurs, f, x)
        if jr is None:
            rejet(f, "aucun joueur près d'une ligne de fond")
            continue
        nom, cote, cx, top, H, y_m = jr
        haut, lat = (top - y) / H, abs(x - cx) / H
        info = dict(joueur=nom, cote=cote, haut=round(haut, 2), lat=round(lat, 2))
        if court is not None:
            try:
                info["y_apex_m"] = round(float(court.pixel_to_court([[x, y]])[0][1]), 1)
            except Exception:
                pass
        if lat > LAT_MAX:
            rejet(f, f"apex pas au-dessus du joueur (écart latéral {lat:.2f} H > {LAT_MAX})", **info)
            continue
        if not (HAUT_MIN <= haut <= HAUT_MAX):
            rejet(f, f"hauteur d'apex {haut:+.2f} H hors [{HAUT_MIN}, {HAUT_MAX}]", **info)
            continue
        av = (fr >= f - 45) & (fr <= f)
        ap = (fr > f) & (fr <= f + 25)
        if not av.any() or (ys[av].max() - y) < MONTEE_MIN * H:
            rejet(f, "pas de montée suffisante avant l'apex", **info)
            continue
        if not ap.any() or (ys[ap].max() - y) < CHUTE_MIN * H:
            rejet(f, "pas de chute après l'apex", **info)
            continue
        m = _impact(vis, k, H, cote)
        impact_trou = False
        if m is None:
            m = _impact_trou(vis, k, H, cote)
            impact_trou = m is not None
        if m is None:
            rejet(f, f"aucun impact dans les {IMPACT_MAX_FRAMES} images après l'apex (lancer non frappé ?)", **info)
            continue
        # début du lancer : dernière image avant l'apex où la balle est encore à la hauteur de la main
        deb = k
        while deb > 0 and fr[k] - fr[deb - 1] <= 60 and ys[deb - 1] - y <= 1.0 * H:
            deb -= 1
        s = {
            "cote": cote,
            "frame_toss": int(fr[deb]),
            "frame_apex": f,
            "frame_impact_approx": int(fr[m]),
            "x": round(float(xs[m]), 1),
            "y": round(float(ys[m]), 1),
            "joueur_lanceur": nom,
            "detail": f"v2 apex_f{f}(haut={haut:.2f}H,lat={lat:.2f}H)->impact_f{int(fr[m])}"
                      + (" [impact dans un trou de tracking]" if impact_trou else ""),
        }
        services.append(s)
        if journal is not None:
            journal.append({"frame": f, "decision": "service", "raison": "ok",
                            "impact": int(fr[m]), **info})

    services.sort(key=lambda s: s["frame_impact_approx"])
    filtres = []
    for s in services:
        if filtres and s["frame_impact_approx"] - filtres[-1]["frame_impact_approx"] < 45:
            if journal is not None:
                journal.append({"frame": s["frame_apex"], "decision": "rejet",
                                "raison": "doublon : un service est déjà détecté à moins de 45 images"})
            continue
        filtres.append(s)
    return filtres


def detecter_services_df_v2(df, df_joueurs, hauteur_frame=1080.0, centre_xm=5.485, centre_px=None,
                            court=None, marge_m=MARGE_DEFAUT_M,
                            max_fenetre_rebond=MAX_FENETRE_REBOND_DEFAUT, journal=None):
    """Détection + serveur (enrichir_avec_joueurs) + rectangle / fautes / let (attacher_fautes_rectangle)."""
    df = retirer_doublons(df)
    services = detecter_services_v2(df, df_joueurs, journal=journal, court=court)
    if df_joueurs is not None:
        services = enrichir_avec_joueurs(services, df_joueurs, centre_xm=centre_xm, centre_px=centre_px)
    if court is not None:
        d = df[df["source"] != "interp"] if "source" in df.columns else df
        services = attacher_fautes_rectangle(services, d, court=court, marge_m=marge_m,
                                             max_fenetre=max_fenetre_rebond)
    return services


def detecter_services_df(
    df,
    hauteur_frame=1080.0,      # ignoré (v2 mesure en hauteurs de joueur)
    min_pts_vert=10,           # ignoré (ancienne détection)
    df_joueurs=None,
    centre_xm=5.485,
    centre_px=None,
    court=None,
    marge_m=MARGE_DEFAUT_M,
    max_fenetre_rebond=MAX_FENETRE_REBOND_DEFAUT,
    journal=None,
):
    """Ancien nom, conservé pour les anciens appels : renvoie vers detecter_services_df_v2."""
    return detecter_services_df_v2(
        df, df_joueurs, hauteur_frame=hauteur_frame, centre_xm=centre_xm,
        centre_px=centre_px, court=court, marge_m=marge_m,
        max_fenetre_rebond=max_fenetre_rebond, journal=journal,
    )


# ---------------------------------------------------------------------------
# Serveur et côté gauche/droite
# ---------------------------------------------------------------------------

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
        # Le cote du service suit le JOUEUR (position reelle), pas la
        # signature de la trajectoire : un serveur proche au lancer tres
        # haut ressemble a un service lointain (ex. match2 f42).
        s["cote"] = "lointain" if float(best["y_m"]) < 12.0 else "proche"
        s["serveur_cx"] = round(cx, 1)
        s["cote_xm"] = "gauche" if xm < centre_xm else "droite"
        if centre_px is not None:
            s["cote_px"] = "gauche" if cx < centre_px else "droite"

    return services


# ---------------------------------------------------------------------------
# Premier rebond du service
# ---------------------------------------------------------------------------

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


def _frappe_adverse(xs, frames, k, vx_min=8.0):
    """Vrai si x change de sens autour de k : c'est une frappe, pas un rebond."""
    a, b = max(0, k - 2), min(len(xs) - 1, k + 2)
    if frames[k] == frames[a] or frames[b] == frames[k]:
        return False
    vx_av = (xs[k] - xs[a]) / (frames[k] - frames[a])
    vx_ap = (xs[b] - xs[k]) / (frames[b] - frames[k])
    return vx_av * vx_ap < 0 and min(abs(vx_av), abs(vx_ap)) >= vx_min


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
        # Une frappe adverse inverse vx : ce n'est pas un rebond au sol.
        if _frappe_adverse(xs, frames, k):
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


def _rebond_service_lointain(vis, f_impact, v_min=18.0, ratio_frein=0.4, dist_min=35.0,
                             amp_min=15.0, delai_min=3, trou_max=6, hauteur_frame=1080.0):
    """Service côté lointain (y augmente vers la caméra). Trois signatures de rebond :
       A) freinage net : la balle descendait vite, ralentit à k et ne réaccélère pas immédiatement
       B) pic de y suivi d'une vraie remontée
       C) freinage sec : vy s'effondre à quasi zéro dans la moitié basse de l'image
          (rebond amorti ou roulement, sans retournement franc de vy)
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

        freinage_sec = (
            v_avant >= v_min
            and v_pas <= 0.15 * v_avant
            and v_pas <= 8.0
            and ys[k] > 0.45 * hauteur_frame
        )

        pic = False
        if ys[k] >= ys[k - 1] and ys[k] >= ys[k + 1]:
            avant = ys[k] - ys[max(0, k - 3)]
            apres = ys[k] - ys[k + 1:k + 4].min()
            pic = avant >= amp_min and apres >= amp_min

        if freinage or pic or freinage_sec:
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


TROU_MAX_REBONDEst = 10    # frames : un « rebond estimé » n'est valable que si la trajectoire
                           # est continue depuis l'impact (sinon ce peut être un coup ultérieur)


def _rebond_estime(df_balle, f_impact, cote, court, max_fenetre):
    """Fallback : rebond non visible (trou de détection pile au contact).
    Prend le premier point post-impact qui entre dans la moitié adverse du
    court en descendant -> position de rebond estimée. Retourne None si la
    trajectoire ne descend pas vers le camp adverse, ou si un trou de
    détection la rend discontinue (le point trouvé peut être un coup
    ultérieur, pas le rebond du service)."""
    if court is None:
        return None
    vis = df_balle[
        (df_balle["visible"] == 1)
        & (df_balle["frame"] > f_impact + 3)
        & (df_balle["frame"] <= f_impact + max_fenetre)
    ].sort_values("frame").head(40)
    if "source" in vis.columns:
        vis = vis[vis["source"] != "interp"]
    if len(vis) < 4:
        return None
    fr_vis = vis["frame"].astype(int).to_numpy()
    m = court.pixel_to_court(vis[["x", "y"]].values.astype(float))
    ym = m[:, 1]
    # Sens de progression vers le camp adverse en ym.
    vers_adverse = ym[-1] > ym[0] if cote == "lointain" else ym[-1] < ym[0]
    if not vers_adverse or abs(ym[-1] - ym[0]) < 2.0:
        return None
    # Premier point ayant franchi le filet + 1m dans le camp adverse.
    # continuité : pas de trou > TROU_MAX_REBONDEst entre l'impact et ce point,
    # sinon ce peut être un coup ultérieur et non le rebond du service.
    for k in range(len(vis)):
        if cote == "lointain" and ym[k] > Y_FILET + 1.0 or \
           cote == "proche" and ym[k] < Y_FILET - 1.0:
            if fr_vis[0] - (f_impact + 3) > TROU_MAX_REBONDEst or \
               np.diff(fr_vis[:k + 1]).max(initial=0) > TROU_MAX_REBONDEst:
                return None
            r = vis.iloc[k]
            return {"frame_rebond": int(r["frame"]),
                    "x_rebond": round(float(r["x"]), 1),
                    "y_rebond": round(float(r["y"]), 1),
                    "estime": True}
    return None


def _rebond_ymax_proche(df_balle, reb, rayon=4):
    """Valide / recale un rebond candidat : le contact au sol est un pic de y
    dans l'image (point le plus bas, balle qui descend avant et remonte
    après). On regarde TOUS les points du CSV, visibles ou non : le vrai
    contact est parfois visible=0 (ex. m1 f978) tandis que le candidat tombe
    sur la phase ascendante (ex. m1 f980). Un pic n'est retenu que si :
      1. y domine sur ~2 pas de chaque côté (pas un seul point bruité) ;
      2. son score est correct (>= max(1, 50 % du meilleur score local)) ;
      3. la trajectoire est cohérente après le contact (pas de saut
         aberrant vers le point suivant, <= 3 images).
    Retourne le rebond ajusté, ou None si aucun pic ne valide le candidat."""
    if reb is None:
        return None
    f_c = float(reb.get("frame_rebond") or reb.get("frame") or 0.0)
    pts = df_balle[(df_balle["frame"] >= f_c - rayon)
                   & (df_balle["frame"] <= f_c + rayon)].sort_values("frame")
    pts = pts[pts["x"].notna() & pts["y"].notna()]
    if len(pts) < 5:
        return reb
    fr = pts["frame"].astype(float).to_numpy()
    xx = pts["x"].astype(float).to_numpy()
    yy = pts["y"].astype(float).to_numpy()
    if "score" in pts.columns:
        ss = np.nan_to_num(pts["score"].astype(float).to_numpy(), nan=0.0)
    else:
        ss = np.zeros(len(pts))
    s_max = float(ss.max())

    def _pic_valide(i):
        # 1) pic de y sur 2 pas de chaque côté
        for k in (1, 2):
            if i - k >= 0 and yy[i] <= yy[i - k]:
                return False
            if i + k < len(pts) and yy[i] < yy[i + k]:
                return False
        # 2) score suffisant par rapport au meilleur score local
        if s_max > 0 and ss[i] < max(1.0, 0.5 * s_max):
            return False
        # 3) cohérence : le point suivant (<= 3 img) ne doit pas sauter
        #    de façon aberrante (> 150 px/image)
        for j in range(i + 1, min(i + 4, len(pts))):
            d_img = fr[j] - fr[i]
            if d_img <= 0:
                continue
            saut = float(np.hypot(xx[j] - xx[i], yy[j] - yy[i])) / d_img
            if saut > 150.0:
                return False
            break
        return True

    pics = [i for i in range(1, len(pts) - 1) if _pic_valide(i)]
    if not pics:
        return None
    i = min(pics, key=lambda k: abs(float(fr[k]) - f_c))
    f_loc = float(fr[i])
    if abs(f_loc - f_c) > rayon:
        return None
    if abs(f_loc - f_c) < 0.6:
        return reb
    nouveau = dict(reb)
    nouveau["frame_rebond"] = int(round(f_loc))
    nouveau["x_rebond"] = round(float(xx[i]), 1)
    nouveau["y_rebond"] = round(float(yy[i]), 1)
    nouveau["ymax_local"] = True
    return nouveau


def trouver_premier_rebond(df_balle, f_impact, cote="lointain", max_fenetre=MAX_FENETRE_REBOND_DEFAUT, court=None):
    """Repère le premier rebond visible après frame_impact_approx selon le camp du serveur.
    Balle.detecter_rebonds en primaire ; helpers spécifiques service en fallback."""
    # 10 frames de contexte AVANT l'impact : les helpers ont besoin de la
    # vitesse d'approche (v_avant) pour reconnaître un freinage de rebond
    vis = df_balle[
        (df_balle["visible"] == 1)
        & (df_balle["frame"] > f_impact - 10)
        & (df_balle["frame"] <= f_impact + max_fenetre)
    ].sort_values("frame").reset_index(drop=True)
    if len(vis) < 3:
        return None

    # Côté proche : le pic de y (vrai contact au sol) est la signature la plus
    # fiable — indépendant de la vitesse, insensible aux sauts de vy parasites.
    # delai_min=6 : vol court accepté (l'impact est parfois surestimé de ~2-5
    # frames quand la balle est perdue autour de la frappe).
    if cote == "proche":
        pic = pic_sol_proche(df_balle, f_impact, max_fenetre=max_fenetre,
                             delai_min=6, court=court)
        if pic is not None:
            return pic

    reb = _premier_rebond_balle(df_balle, f_impact, max_fenetre)
    if reb:
        reb = _rebond_ymax_proche(df_balle, reb)
    if reb:
        # Garde temps de vol (côté proche, impact fiable) : une balle de service
        # met ~10 frames minimum à atteindre le sol ; en dessous c'est du bruit
        # ou un contact filet, pas un rebond.
        f_reb = int(reb.get("frame_rebond") or reb.get("frame") or 0)
        if cote != "proche" or f_reb >= f_impact + 10:
            return reb

    # Côté lointain : f_impact peut être surestimé de ~10-25 frames quand la
    # balle est perdue autour de l'impact (trou de détection) — on décale le
    # repère des helpers pour ne pas rater un rebond proche du VRAI impact.
    # Côté proche : on décale le repère de +7 pour exiger un vol >= 10 frames.
    if cote == "proche":
        reb = _rebond_proche(vis, f_impact + 7)
    elif cote == "lointain":
        reb = _rebond_service_lointain(vis, f_impact - 12, hauteur_frame=1080.0)
    else:
        reb = None
    if reb:
        return reb
    # Dernier recours : rebond tombé dans un trou de détection.
    return _rebond_estime(df_balle, f_impact, cote, court, max_fenetre)


# ---------------------------------------------------------------------------
# Contact avec le filet
# ---------------------------------------------------------------------------

def _y_filet_px(court, x_px):
    """Hauteur (y en pixels) de la ligne du filet au sol, à l'abscisse x_px."""
    return court.y_filet_px(x_px)


def _vx_mediane_apres(xs, frames, k, nb_pas=3):
    """Médiane des vitesses horizontales pas-à-pas juste après l'indice k."""
    vitesses = []
    fin = min(len(xs) - 1, k + nb_pas)
    for idx in range(k, fin):
        dt = frames[idx + 1] - frames[idx]
        if dt > 0:
            vitesses.append(abs((xs[idx + 1] - xs[idx]) / dt))
    return float(np.median(vitesses)) if vitesses else None


def _vitesse_px(xs, ys, frames, a, b):
    """Vitesse (px/image) sur le CHEMIN parcouru de l'indice a à b (somme des pas), et non le
    déplacement entre les deux bouts : sur une fenêtre qui contient un rebond, la trajectoire
    fait un coude et le déplacement paraît faible alors que la balle va toujours aussi vite
    (c'était un faux « ralentissement »). None si les deux images sont identiques."""
    if b < a:
        a, b = b, a
    dt = frames[b] - frames[a]
    if dt <= 0:
        return None
    chemin = float(np.sum(np.hypot(np.diff(xs[a:b + 1]), np.diff(ys[a:b + 1]))))
    return chemin / dt


def _rapport_vitesse(xs, ys, frames, k, fin_av):
    """vitesse sur les 3 pas APRÈS k / vitesse sur les 3 pas AVANT (jusqu'à l'indice fin_av).
    Un vrai contact avec le filet donne un rapport bas ; une balle qui passe, un rapport proche de 1.
    None si on ne peut pas mesurer."""
    v_av = _vitesse_px(xs, ys, frames, max(0, k - 3), fin_av)
    v_ap = _vitesse_px(xs, ys, frames, k, min(len(xs) - 1, k + 3))
    if v_av is None or v_ap is None or v_av < 1e-6:
        return None
    return v_ap / v_av


def _mesures_filet(filet):
    """Texte des mesures d'un contact filet, pour que le verdict soit vérifiable à l'œil."""
    if not filet or "ratio_v" not in filet:
        return ""
    return f"(delai={filet['delai']} img, v_apres/v_avant={filet['ratio_v']:.2f})"


def _filet_incompatible_avec_rebond(filet, rebond, court, fps=FPS_DEFAUT):
    """Texte expliquant pourquoi le contact filet est impossible, ou None s'il est compatible.
    Le rebond est AU SOL : sa position en mètres est fiable (pas la position du contact, balle en l'air).
    Après avoir touché le filet, la balle est très ralentie : elle ne peut pas rebondir 4 m plus loin
    quelques images plus tard. On calcule la vitesse moyenne implicite filet -> rebond."""
    if not filet or rebond is None or court is None:
        return None
    if filet.get("type") not in ("filet_passe", "filet_trou", "filet_effleure"):
        return None
    f_reb = rebond.get("frame_rebond") or rebond.get("frame")
    if not f_reb:
        return None
    _, ym_b = court.pixel_to_court([[float(rebond["x_rebond"]), float(rebond["y_rebond"])]])[0]
    dist_m = abs(float(ym_b) - Y_FILET)
    dt_s = max((float(f_reb) - float(filet["frame_filet"])) / fps, 1.0 / fps)
    v = dist_m / dt_s
    if v > V_MAX_APRES_FILET_M_S:
        return (f"f{filet['frame_filet']} contact filet incompatible avec le rebond f{int(f_reb)} : "
                f"{dist_m:.1f} m en {dt_s * 1000:.0f} ms = {v:.0f} m/s (max {V_MAX_APRES_FILET_M_S:.0f} "
                f"pour une balle ralentie par le filet)")
    return None


def detecter_contact_filet(vis, court, f_impact, cote_serveur,
                           bande_haut_px=110.0, bande_bas_px=25.0,
                           vx_min=6.0, ratio_vx=0.25, retour_min=3.0, trou_max=6, debug=None):
    """Cherche un contact avec le filet après le service.
    Retourne {"frame_filet", "type", "delai", "ratio_v"} ou None.
      type = "filet_passe"         : la balle passe de l'autre côté (vx s'effondre ET la balle ralentit)
      type = "filet_dans_son_camp"  : la balle repart vers le serveur (faute)
      type = "filet_trou" / "filet_effleure" : contact probable, vu seulement indirectement
    vis = points visibles de la balle après l'impact, triés par frame.
    debug (liste) reçoit la raison de chaque candidat rejeté.

    Deux garde-fous contre les faux contacts :
      - le filet est repéré par la hauteur d'image (y) ; une balle HAUTE près du serveur (impact, lancer)
        a la même hauteur d'image que le filet : aucun contact avant DELAI_FILET_MIN images après l'impact ;
      - un vrai contact RALENTIT la balle : vitesse après <= RATIO_VITESSE_FILET x vitesse avant."""
    frames = vis["frame"].astype(int).values
    xs = vis["x"].astype(float).values
    ys = vis["y"].astype(float).values
    sens = -1.0 if cote_serveur == "proche" else 1.0   # sens de y vers l'adversaire

    def rejeter(k, raison):
        if debug is not None:
            debug.append(f"f{frames[k]} {raison}")

    for k in range(3, len(vis) - 3):
        if frames[k] <= f_impact or frames[k + 3] - frames[k - 3] > 2 * trou_max:
            continue
        y_net = _y_filet_px(court, xs[k])
        delai = int(frames[k] - f_impact)

        # Contact filet masqué par un trou : la balle est dans la bande du
        # filet avant ET après un trou de détection >2 frames -> le contact
        # s'est produit pendant le trou -> let probable (si la balle a ralenti).
        if frames[k] - frames[k - 1] > 2:
            y_net_a = _y_filet_px(court, xs[k - 1])
            y_net_b = y_net
            dans_a = y_net_a - bande_haut_px <= ys[k - 1] <= y_net_a + bande_bas_px + 60.0
            dans_b = y_net_b - bande_haut_px <= ys[k] <= y_net_b + bande_bas_px + 60.0
            if dans_a and dans_b:
                if frames[k - 1] < f_impact + DELAI_FILET_MIN:
                    rejeter(k - 1, "trou trop près de l'impact (balle haute près du serveur, pas le filet)")
                else:
                    r = _rapport_vitesse(xs, ys, frames, k, k - 1)
                    if r is not None and r <= RATIO_VITESSE_FILET:
                        return {"frame_filet": int(frames[k - 1]), "type": "filet_trou",
                                "delai": int(frames[k - 1] - f_impact), "ratio_v": r}
                    rejeter(k - 1, "trou dans la bande du filet sans ralentissement mesuré "
                                   f"(v_apres/v_avant={'?' if r is None else f'{r:.2f}'})")

        # Effleurement : à l'approche du filet, vy s'effondre ou rebondit
        # brutalement d'une frame à l'autre (contact avec le filet) -> let.
        if (delai >= DELAI_FILET_MIN and y_net - 220.0 <= ys[k] <= y_net - 60.0
                and frames[k + 2] - frames[k - 1] <= 4):
            vy_in = (ys[k] - ys[k - 1]) / max(frames[k] - frames[k - 1], 1)
            # Effondrement persistant sur 2 frames : un vrai contact filet fait
            # perdre de la vitesse plusieurs frames ; un creux d'une frame est
            # du bruit de tracking.
            v1 = (ys[k + 1] - ys[k]) / max(frames[k + 1] - frames[k], 1)
            v2 = (ys[k + 2] - ys[k + 1]) / max(frames[k + 2] - frames[k + 1], 1)
            if vy_in >= 15.0 and v1 <= 0.35 * vy_in and v2 <= 0.5 * vy_in:
                return {"frame_filet": int(frames[k]), "type": "filet_effleure",
                        "delai": delai, "ratio_v": v1 / vy_in}

        if not (y_net - bande_haut_px <= ys[k] <= y_net + bande_bas_px):
            continue                                    # pas dans la bande du filet
        if delai < DELAI_FILET_MIN:
            rejeter(k, f"dans la bande du filet {delai} img après l'impact : trop tôt")
            continue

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
                if dy_suite * sens >= -2.0:
                    continue
            return {"frame_filet": int(frames[k]), "type": "filet_dans_son_camp",
                    "delai": delai, "ratio_v": _rapport_vitesse(xs, ys, frames, k, k) or 0.0}
        if vx_tue:
            r = _rapport_vitesse(xs, ys, frames, k, k)
            if r is not None and r <= RATIO_VITESSE_FILET:
                return {"frame_filet": int(frames[k]), "type": "filet_passe",
                        "delai": delai, "ratio_v": r}
            rejeter(k, "vx s'effondre mais la balle ne ralentit pas "
                       f"(v_apres/v_avant={'?' if r is None else f'{r:.2f}'}) : pas un contact")
    return None


def _chemin_px(fr, xs, ys, a, b):
    """Vitesse (px/img) sur le chemin parcouru entre les indices a et b."""
    dt = fr[b] - fr[a]
    if dt <= 0:
        return None
    return float(np.sum(np.hypot(np.diff(xs[a:b + 1]), np.diff(ys[a:b + 1])))) / dt


def detecter_effleurement_filet(vis, court, f_impact, bande_haut_px=220.0, bande_bas_px=25.0):
    """Let par effleurement SANS changement de direction : la balle perd sa vitesse et la garde perdue.
    Fonctionne pour les deux côtés (n'utilise pas le signe de vy). Retourne un dict compatible
    avec _mesures_filet / _filet_incompatible_avec_rebond, ou None."""
    fr = vis["frame"].astype(int).values
    xs = vis["x"].astype(float).values
    ys = vis["y"].astype(float).values
    meilleur = None

    for k in range(1, len(vis) - 1):
        if fr[k] < f_impact + DELAI_FILET_MIN:
            continue
        y_net = _y_filet_px(court, xs[k])
        if not (y_net - bande_haut_px <= ys[k] <= y_net + bande_bas_px):
            continue

        a = int(np.searchsorted(fr, fr[k] - FEN_EFFLEURE))                    # fenêtre avant
        b = int(np.searchsorted(fr, fr[k] + FEN_EFFLEURE, side="right")) - 1  # fenêtre après
        if k - a < 2 or b <= k or fr[b] - fr[k] < 3:
            continue
        v_av, v_ap = _chemin_px(fr, xs, ys, a, k), _chemin_px(fr, xs, ys, k, b)
        if not v_av or v_ap is None or v_av < V_AVANT_MIN_PX:
            continue

        # fenêtre « queue » : la balle reste lente après (un simple creux ne suffit pas)
        c = int(np.searchsorted(fr, fr[k] + FEN_EFFLEURE + 1))
        d = int(np.searchsorted(fr, fr[k] + 2 * FEN_EFFLEURE, side="right")) - 1
        v_q = _chemin_px(fr, xs, ys, c, d) if (d > c and fr[d] - fr[c] >= 2) else None

        ratio = v_ap / v_av
        if ratio > RATIO_EFFLEURE_MAX:
            continue
        if v_q is not None and v_q / v_av > RATIO_QUEUE_MAX:
            continue
        if meilleur is None or ratio < meilleur["ratio_v"]:
            meilleur = {"frame_filet": int(fr[k]), "type": "filet_effleure",
                        "delai": int(fr[k] - f_impact), "ratio_v": float(ratio),
                        "v_avant": round(v_av, 1), "v_apres": round(v_ap, 1)}
    return meilleur


# ---------------------------------------------------------------------------
# Faute de rectangle / let
# ---------------------------------------------------------------------------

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

    # Distance signée à la ligne la plus proche du rectangle (> 0 dedans, < 0 dehors). Sous
    # MARGE_LIMITE_M l'erreur de l'homographie suffit à renverser le verdict : on le signale.
    d_ligne = min(xm - x_min_cible, x_max_cible - xm, ym - y_min_cible, y_max_cible - ym)
    limite = abs(d_ligne) <= MARGE_LIMITE_M
    mention = f" [LIMITE : à {abs(d_ligne):.2f} m d'une ligne]" if limite else ""

    if dans_x and dans_y:
        return {
            "faute": False,
            "type_faute": None,
            "cote_cible": cote_cible,
            "rebond_m": (round(xm, 2), round(ym, 2)),
            "distance_ligne_m": round(d_ligne, 2),
            "limite": limite,
            "detail_faute": f"ok_rectangle({cote_cible}, xm={xm:.2f}, ym={ym:.2f}){mention}",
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
        "distance_ligne_m": round(d_ligne, 2),
        "limite": limite,
        "detail_faute": " + ".join(raisons) + mention,
    }


def attacher_fautes_rectangle(services, df_balle, court: Court, marge_m=0.0, max_fenetre=MAX_FENETRE_REBOND_DEFAUT,
                              fps=FPS_DEFAUT):
    df_balle = retirer_doublons(df_balle)          # pas nuls = faux rebonds / contacts filet
    for s in services:
        f_imp = s["frame_impact_approx"]
        # 10 frames de contexte avant l'impact : detecter_contact_filet a besoin
        # de points passés pour estimer vy_in/vy_out autour du contact filet.
        vis = df_balle[(df_balle["visible"] == 1) & (df_balle["frame"] > f_imp - 10)
                       & (df_balle["frame"] <= f_imp + max_fenetre)] \
                .sort_values("frame").reset_index(drop=True)

        # On exclut les points interpolés : ils combleraient les trous de
        # détection et masqueraient un éventuel contact filet (filet_trou).
        if "source" in vis.columns:
            vis = vis[vis["source"] != "interp"].reset_index(drop=True)

        rebond = trouver_premier_rebond(df_balle, f_imp, cote=s["cote"],
                                        max_fenetre=max_fenetre, court=court)

        # Plausibilité : le rebond d'un service doit tomber dans la moitié adverse
        # du court (ym > filet pour un service lointain, < filet pour proche).
        # Sinon c'est un faux positif (bruit de détection) -> on l'écarte.
        if rebond is not None and court is not None:
            _, yb = court.pixel_to_court(
                [[float(rebond["x_rebond"]), float(rebond["y_rebond"])]]
            )[0]
            yb = float(yb)
            if (s["cote"] == "lointain" and yb < Y_FILET - 3.0) or \
               (s["cote"] == "proche" and yb > Y_FILET + 3.0):
                rebond = None

        vis_filet = vis[vis["frame"] <= rebond["frame_rebond"]] if rebond else vis
        dbg_filet = []
        filet = detecter_contact_filet(vis_filet.reset_index(drop=True), court, f_imp, s["cote"],
                                       debug=dbg_filet)
        if filet is None:
            # repli : effleurement sans changement net de direction (3 indices faibles)
            filet = detecter_effleurement_filet(vis_filet.reset_index(drop=True), court, f_imp)
        incompat = _filet_incompatible_avec_rebond(filet, rebond, court, fps)
        if incompat:
            dbg_filet.append(incompat)
            filet = None
        s["filet"], s["let"], s["rebond"] = filet, False, rebond
        s["filet_rejete"] = dbg_filet

        if filet and filet["type"] == "filet_dans_son_camp":
            s.update({"rebond": None, "faute": True, "type_faute": "filet",
                      "detail_faute": f"filet_dans_son_camp_f{filet['frame_filet']}"})
            continue

        s.update(evaluer_faute_rectangle(s, rebond, court=court, marge_m=marge_m))
        if dbg_filet and not filet:
            # contact filet envisagé puis écarté : on garde la raison, pour comprendre un verdict
            s["detail_faute"] = f"{s.get('detail_faute', '')} | filet_ecarte: {'; '.join(dbg_filet[:2])}"

        # Rebond de service caché derrière le filet (service proche) : le « rebond »
        # détecté hors case est en fait le premier point visible après un trou de
        # détection. INFÉRENCE, pas une mesure -> confiance "faible".
        if (rebond is not None and filet is None and court is not None
                and s.get("faute") is True and s.get("type_faute") == "faute_rectangle"):
            cache = rebond_cache_par_filet(vis, rebond, f_imp, court,
                                           filet=filet, cote=s["cote"])
            if cache is not None:
                s["faute"] = False
                s["type_faute"] = None
                s["confiance"] = "faible"
                s["rebond_cache"] = cache
                s["detail_faute"] = (texte_rebond_cache(cache, rebond)
                                     + " | " + s.get("detail_faute", ""))

        # Filet touche mais aucun rebond vu : la balle est perdue en bord
        # d'image apres le contact. On estime la chute au point le plus bas
        # de la trajectoire post-filet pour trancher let/faute — une balle
        # qui touche le filet puis tombe hors case est une FAUTE, pas un let
        # (ex. match2 m2 ~f358).
        if rebond is None and filet and s.get("faute") is None and court is not None:
            post_filet = df_balle[
                (df_balle["visible"] == 1)
                & (df_balle["frame"] > filet["frame_filet"])
                & (df_balle["frame"] <= filet["frame_filet"] + 80)
            ].sort_values("frame")
            if "source" in post_filet.columns:
                post_filet = post_filet[post_filet["source"] != "interp"]
            if len(post_filet) >= 3:
                bas = post_filet.loc[post_filet["y"].astype(float).idxmax()]
                # continuité : le point bas doit appartenir à la même volée que le
                # contact filet — un trou > TROU_MAX_REBONDEst avant lui signifie
                # qu'on regarde un coup ultérieur (ex. mp4 f450 après un trou de 46 img).
                fr_pf = post_filet["frame"].astype(int).to_numpy()
                i_bas = int(np.where(fr_pf == int(bas["frame"]))[0][0])
                if fr_pf[0] - int(filet["frame_filet"]) <= TROU_MAX_REBONDEst and \
                   np.diff(fr_pf[:i_bas + 1]).max(initial=0) <= TROU_MAX_REBONDEst:
                    reb_est = {
                        "frame_rebond": int(bas["frame"]),
                        "x_rebond": float(bas["x"]),
                        "y_rebond": float(bas["y"]),
                        "estime": True,
                    }
                    s["rebond"] = reb_est
                    s.update(evaluer_faute_rectangle(s, reb_est, court=court, marge_m=marge_m))

        # Rebond collé au filet : la balle est morte sur le filet.
        # Let si elle reste côté receveur, FAUTE si elle revient côté serveur
        # (filet_dans_son_camp) — on regarde la suite de la trajectoire.
        if rebond is not None and court is not None and s.get("faute") is not True:
            _, ym_b = court.pixel_to_court(
                [[float(rebond["x_rebond"]), float(rebond["y_rebond"])]]
            )[0]
            if abs(float(ym_b) - Y_FILET) < 0.4:
                f_rb = int(rebond.get("frame_rebond") or rebond.get("frame") or 0)
                post = df_balle[
                    (df_balle["visible"] == 1)
                    & (df_balle["frame"] > f_rb)
                    & (df_balle["frame"] <= f_rb + 60)
                ].sort_values("frame")
                if "source" in post.columns:
                    post = post[post["source"] != "interp"]
                nb_srv = nb_post = 0
                if len(post):
                    m_post = court.pixel_to_court(
                        post[["x", "y"]].values.astype(float)
                    )
                    for ym_p in m_post[:, 1]:
                        nb_post += 1
                        if (s["cote"] == "proche" and ym_p > Y_FILET) or \
                           (s["cote"] == "lointain" and ym_p < Y_FILET):
                            nb_srv += 1
                if nb_post and nb_srv / nb_post > 0.5:
                    s["faute"] = True
                    s["type_faute"] = "filet"
                    s["detail_faute"] = (
                        f"filet_dans_son_camp(ym={float(ym_b):.2f}, "
                        f"{nb_srv}/{nb_post} pts cote serveur) | "
                        f"{s.get('detail_faute', '')}"
                    )
                else:
                    s["let"] = True
                    s["detail_faute"] = (
                        f"LET_rebond_pres_filet(ym={float(ym_b):.2f}) | "
                        f"{s.get('detail_faute', '')}"
                    )

        if filet and filet["type"] == "filet_passe":
            if s["faute"] is False:
                s["let"] = True
                s["detail_faute"] = (f"LET_filet_f{filet['frame_filet']}{_mesures_filet(filet)} "
                                     f"| {s['detail_faute']}")
            elif s["faute"] is True:
                s["detail_faute"] = f"filet_f{filet['frame_filet']} puis {s['detail_faute']}"

        if filet and filet["type"] in ("filet_effleure", "filet_trou") \
                and s["faute"] is not True:
            s["let"] = True
            s["detail_faute"] = (
                f"LET_{filet['type']}_f{filet['frame_filet']}{_mesures_filet(filet)} "
                f"| {s.get('detail_faute', '')}"
            )
    return services


# ---------------------------------------------------------------------------
# Ace, numéro de service, points
# ---------------------------------------------------------------------------

def _receveur_touche(df_balle, df_joueurs, cote_serveur, f_b, fenetre=45, marge_px=40.0):
    """True si la balle passe dans la boîte du receveur après le rebond,
    False si elle ne la touche jamais, None si le receveur n'est pas suivi.
    Attention : une simple proximité ne prouve pas le contact (la balle peut
    traverser la boîte sans être jouée) -> utilisé seulement en dernier recours,
    après les preuves cinématiques (retour, double rebond)."""
    if df_joueurs is None or len(df_joueurs) == 0:
        return None
    camp = (df_joueurs["y_m"] < 12.0) if cote_serveur == "proche" else (df_joueurs["y_m"] >= 12.0)
    rec = df_joueurs[camp]
    if rec.empty:
        return None
    boites = {}
    for r in rec.itertuples():
        boites.setdefault(int(r.frame_csv), []).append((r.x1, r.y1, r.x2, r.y2))
    pts = df_balle[(df_balle["visible"] == 1) & (df_balle["frame"] > f_b) & (df_balle["frame"] <= f_b + fenetre)]
    if "source" in pts.columns:
        pts = pts[pts["source"] != "interp"]
    vu = False
    for f, x, y in zip(pts["frame"], pts["x"], pts["y"]):
        for ff in (int(f) - 1, int(f), int(f) + 1):
            for (x1, y1, x2, y2) in boites.get(ff, []):
                vu = True
                if np.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2)) <= marge_px:
                    return True
    return False if vu else None


def _cassure_vx_entre(frames, xs, ys, f_debut, f_fin, min_vx=2.0):
    """True si la vitesse horizontale change de signe de façon soutenue entre
    f_debut et f_fin : signature d'une frappe (le retour inverse le cap de la
    balle), pas d'un simple rebond qui conserve sa direction."""
    idx = np.where((frames > f_debut) & (frames <= f_fin))[0]
    if len(idx) < 8:
        return False
    sub_f = frames[idx]
    sub_x = xs[idx]
    vx = np.diff(sub_x) / np.maximum(np.diff(sub_f), 1.0)
    if len(vx) < 6:
        return False
    # lissage sur 3 paires pour réduire le bruit de détection
    k = np.ones(3) / 3.0
    vx_s = np.convolve(vx, k, mode="same")
    # zones de signe soutenu : >=3 paires consécutives avec |vx| > min_vx
    signes = []
    for v in vx_s:
        if v > min_vx:
            signes.append(1)
        elif v < -min_vx:
            signes.append(-1)
        else:
            signes.append(0)
    # contraction des zéros : on cherche deux zones non nulles de signes
    # opposés séparées par au moins une zone nulle ou un passage par zéro
    zones = []
    for sg in signes:
        if zones and zones[-1][0] == sg:
            zones[-1][1] += 1
        else:
            zones.append([sg, 1])
    zones = [z for z in zones if z[0] != 0 and z[1] >= 3]
    for a, b in zip(zones[:-1], zones[1:]):
        if a[0] != b[0]:
            return True
    return False

def detecter_aces(services, df_balle, court=None, hauteur_frame=1080.0,
                  fenetre_retour=110, marge_filet_px=90.0, df_joueurs=None):
    """Pour chaque service 'service_valide' avec rebond, détermine si le receveur
    a renvoyé la balle :
    - retour détecté (la trajectoire repasse le filet vers le camp serveur
      sur >= 3 frames consécutives) -> ace=False ;
    - second rebond sans retour (double frappe) -> ace=True ;
    - sinon -> ace=None (incertain).
    Le gagnant d'un ace est le serveur (s['cote'])."""
    for s in services or []:
        s["ace"] = None
    if not services or df_balle is None or df_balle.empty:
        return services

    ordre = sorted(services, key=lambda s: int(s.get("frame_impact_approx") or 0))
    for idx, s in enumerate(ordre):
        if s.get("resultat") != "service_valide":
            continue
        reb = s.get("rebond") or {}
        f_b = int(reb.get("frame_rebond") or reb.get("frame") or 0)
        if f_b <= 0:
            continue

        # Proximité boîte receveur : indicative seulement (la balle peut
        # traverser la boîte sans être jouée) -> consultée en dernier recours,
        # après les preuves cinématiques (retour, double rebond).
        touche = _receveur_touche(df_balle, df_joueurs, s["cote"], f_b)

        # Garde-fou : si la trajectoire impact->rebond a sauté de piste
        # (trou >4 frames ou saut >200 px), on ne peut pas juger si le receveur
        # a touché la balle -> pas d'ace, on reste incertain.
        f_imp = int(s.get("frame_impact_approx") or 0)
        seg = df_balle[
            (df_balle["visible"] == 1)
            & (df_balle["frame"] > f_imp)
            & (df_balle["frame"] <= f_b)
        ].sort_values("frame")
        if "source" in seg.columns:
            seg = seg[seg["source"] != "interp"]
        if len(seg) >= 2:
            fv = seg["frame"].to_numpy()
            xv = seg["x"].to_numpy(dtype=float)
            yv = seg["y"].to_numpy(dtype=float)
            for k in range(1, len(seg)):
                if fv[k] - fv[k - 1] > 6 or \
                   float(np.hypot(xv[k] - xv[k - 1], yv[k] - yv[k - 1])) > 300.0:
                    s["ace"] = None
                    s["ace_motif"] = "piste_douteuse_impact_rebond"
                    break
            else:
                s["ace_motif"] = None
            if s.get("ace_motif") == "piste_douteuse_impact_rebond":
                continue

        f_suivant = min(
            [int(t.get("frame_impact_approx") or 0) for t in ordre[idx + 1:]
             if int(t.get("frame_impact_approx") or 0) > f_b],
            default=f_b + fenetre_retour,
        )
        f_fin = min(f_suivant, f_b + fenetre_retour)
        src_ok = df_balle["source"] != "interp" if "source" in df_balle.columns \
            else pd.Series(True, index=df_balle.index)
        vis = df_balle[
            (df_balle["visible"] == 1)
            & src_ok
            & (df_balle["frame"] > f_b)
            & (df_balle["frame"] <= f_fin)
        ].sort_values("frame")
        if len(vis) < 4:
            continue

        # Tronquer à la rupture de piste : trou >8 frames ou saut spatial
        # >250 px = la balle a été perdue ou le tracker a accroché autre chose.
        # Seuils assouplis : un retour peut traverser un court trou de
        # détection (ballon perdu puis ré-acquis en pleine frappe).
        frames_v = vis["frame"].to_numpy()
        xs_v = vis["x"].to_numpy(dtype=float)
        ys_v = vis["y"].to_numpy(dtype=float)
        coupure = len(vis)
        for k in range(1, len(vis)):
            if frames_v[k] - frames_v[k - 1] > 8 or \
               float(np.hypot(xs_v[k] - xs_v[k - 1], ys_v[k] - ys_v[k - 1])) > 250.0:
                coupure = k
                break
        # Piste complète pour le retour : un saut spatial après un trou peut être
        # la balle ré-acquise de l'autre côté du court (le receveur a frappé pendant
        # l'occlusion). Le scan de double rebond, lui, reste sur la partie continue.
        vis_complet = vis.reset_index(drop=True)
        vis = vis.iloc[:coupure].reset_index(drop=True)

        # 1) Retour : la balle repasse le filet vers le camp du serveur.
        #    En coordonnees court (ym vs Y_FILET) : plus robuste que le seuil
        #    pixel. >= 3 points visibles consecutifs du cote serveur.
        retour = False
        if court is not None and len(vis_complet):
            m_vis = court.pixel_to_court(vis_complet[["x", "y"]].values.astype(float))
            run = 0
            for ym_p in m_vis[:, 1]:
                if (s["cote"] == "lointain" and ym_p < Y_FILET - 0.3) or \
                   (s["cote"] == "proche" and ym_p > Y_FILET + 0.3):
                    run += 1
                else:
                    run = 0
                if run >= 3:
                    retour = True
                    break
        else:
            run = 0
            for _, r in vis_complet.iterrows():
                x, y = float(r["x"]), float(r["y"])
                y_net = hauteur_frame * 0.479
                if s["cote"] == "lointain" and y < y_net - marge_filet_px:
                    run += 1
                elif s["cote"] == "proche" and y > y_net + marge_filet_px:
                    run += 1
                else:
                    run = 0
                if run >= 3:
                    retour = True
                    break
        if retour:
            s["ace"] = False
            continue
        if len(vis) < 4:
            s["ace"] = None
            s["ace_motif"] = "piste_perdue"
            continue

        # 2) Double frappe : second rebond côté RECEVEUR avant le prochain service
        #    (un double rebond côté serveur après un retour n'est pas un ace).
        #    Scan direct des pics de y (contact au sol) : detecter_rebonds rate
        #    les rebonds amortis et invente des contacts sur les balles hautes.
        y_net_px = hauteur_frame * 0.479
        receveur = "lointain" if s["cote"] == "proche" else "proche"
        w = vis[["frame", "x", "y"]].to_numpy()
        wf, wx, wy = w[:, 0], w[:, 1], w[:, 2]
        double = False
        for k in range(2, len(w) - 2):
            if wf[k] <= f_b + 8:
                continue
            # max local de y = contact au sol (la balle est au plus bas de l'image)
            if not (wy[k] >= wy[k - 1] and wy[k] >= wy[k + 1]
                    and wy[k] > wy[k - 2] and wy[k] > wy[k + 2]):
                continue
            # la balle doit repartir vers le haut (y diminue) d'au moins 2 px
            apres = wy[k + 1:min(len(wy), k + 7)]
            if not (len(apres) and (wy[k] - float(apres.min())) >= 2.0):
                continue
            if court is not None:
                try:
                    xm_r, ym_r = (float(v) for v in
                                  court.pixel_to_court([[wx[k], wy[k]]])[0])
                except Exception:
                    continue
                # projection aberrante (balle haute/loin) : pas un vrai contact sol
                if ym_r < Y_MIN_PLAUSIBLE_M or ym_r > Y_MAX_PLAUSIBLE_M \
                        or xm_r < X_MIN_PLAUSIBLE_M or xm_r > X_MAX_PLAUSIBLE_M:
                    continue
                cote_r = "proche" if ym_r >= Y_FILET else "lointain"
            else:
                cote_r = "proche" if wy[k] > y_net_px else "lointain"
            if cote_r == receveur:
                # un pic de sol côté receveur n'est un second rebond que si la
                # balle n'a pas été frappée entre-temps : un retour qui rebondit
                # produit le même pic. Cassure de vx = frappe -> pas un ace.
                # La frappe peut survenir plusieurs images après le pic (trou de
                # tracking) : on regarde jusqu'à pic+45 img.
                f_fin_cass = min(float(wf[-1]), wf[k] + 45.0)
                if _cassure_vx_entre(wf, wx, wy, f_b, f_fin_cass):
                    break
                double = True
                break
        if double:
            # Deux contacts au sol : aucun retour possible -> ace certain,
            # même si la balle a approché la boîte du receveur.
            s["ace"] = True
            s["ace_motif"] = "double_rebond"
        elif touche is True:
            s["ace"] = False
            s["ace_motif"] = "receveur_touche_balle"
        elif int(frames_v[coupure - 1]) - f_b <= 45:
            # Piste continue courte sans retour : la balle est morte après le
            # rebond (le receveur n'a pas touché) -> ace.
            s["ace"] = True
            s["ace_motif"] = "pas_de_retour"
        else:
            s["ace"] = None
            s["ace_motif"] = None
    return services

def analyser_services_et_points(services, pts_initiaux=None, df_balle=None, court=None, df_joueurs=None):
    """À partir de la liste `services` de `detecter_services_df` :
    - compte les services consécutifs du même côté ;
    - marque `numero_service` (1 ou 2) et `point_gagnant` ;
    - attribue +1 point à l'adversaire uniquement en cas de faute sur le 2e service ;
    - si `df_balle` est fourni, détecte les aces (point pour le serveur)."""
    adv = {"proche": "lointain", "lointain": "proche"}
    pts = {"proche": 0, "lointain": 0} if pts_initiaux is None else dict(pts_initiaux)
    if df_balle is not None:
        df_balle = retirer_doublons(df_balle)

    nb_meme_cote = {"proche": 0, "lointain": 0}
    en_deuxieme = {"proche": False, "lointain": False}
    dernier_cote = None
    details = []

    for s in sorted(services or [], key=lambda x: int(x.get("frame_impact_approx", 0))):
        cote = s.get("cote")
        if cote not in ("proche", "lointain"):
            continue

        # Nouveau côté : réinitialise le compteur de l'ancien côté
        if dernier_cote is not None and cote != dernier_cote:
            nb_meme_cote[dernier_cote] = 0
            en_deuxieme[dernier_cote] = False
        dernier_cote = cote

        nb_meme_cote[cote] += 1
        s["services_meme_cote"] = nb_meme_cote[cote]

        # Cas d'un let : on rejoue, pas de point ni d'avancement de balle
        if s.get("let") is True:
            s["numero_service"] = 2 if en_deuxieme[cote] else 1
            s["point_gagnant"] = None
            s["resultat"] = "let"
            details.append({
                "frame": s.get("frame_impact_approx"),
                "cote": cote,
                "services_meme_cote": nb_meme_cote[cote],
                "numero_service": s["numero_service"],
                "resultat": "let",
                "point_gagnant": None,
            })
            continue

        num_srv = 2 if en_deuxieme[cote] else 1
        s["numero_service"] = num_srv
        est_faute = s.get("faute") is True

        if est_faute:
            if num_srv == 1:
                # 1re balle faute -> on passe au 2e service du même côté, pas de point
                en_deuxieme[cote] = True
                s["point_gagnant"] = None
                resultat = "faute_1er_service"
            else:
                # 2e balle faute -> double faute, point pour l'adversaire
                gagnant = adv[cote]
                pts[gagnant] += 1
                en_deuxieme[cote] = False
                nb_meme_cote[cote] = 0
                s["point_gagnant"] = gagnant
                resultat = "faute_2e_service_double_faute"
        else:
            # Service valide -> l'échange démarre, prochaine balle = 1er service
            en_deuxieme[cote] = False
            s["point_gagnant"] = None
            resultat = "service_valide"
        s["resultat"] = resultat

        details.append({
            "frame": s.get("frame_impact_approx"),
            "cote": cote,
            "services_meme_cote": nb_meme_cote[cote],
            "numero_service": num_srv,
            "resultat": resultat,
            "point_gagnant": s["point_gagnant"],
        })

    # Aces : un service valide où le receveur ne renvoie pas = point pour le serveur.
    if df_balle is not None:
        detecter_aces(services, df_balle, court=court, df_joueurs=df_joueurs)
        for s in services:
            if s.get("ace") is not True or s.get("point_gagnant") is not None:
                continue
            gagnant = s.get("cote")
            if gagnant not in pts:
                continue
            pts[gagnant] += 1
            s["point_gagnant"] = gagnant
            for d in details:
                if d.get("frame") == s.get("frame_impact_approx") \
                        and d.get("cote") == s.get("cote"):
                    d["resultat"] = "ace"
                    d["point_gagnant"] = gagnant

    return {
        "services": services,
        "details": details,
        "points": pts,
    }

    