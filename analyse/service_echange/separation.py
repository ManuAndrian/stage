"""
Séparation rebonds / frappes + verdict dedans/dehors.

À mettre dans le même dossier que balle.py (aucune autre dépendance du projet).

RÈGLE (côté PROCHE seulement) : rapport = vitesse de la balle dans l'image APRÈS l'événement
÷ vitesse AVANT.
    rapport < 1,0   -> "rebond"   (la balle perd de l'énergie)
    rapport > 1,8   -> "frappe"   (la raquette en donne)
    entre les deux  -> "incertain"
Sur les vidéos de test : rebonds de 0,10 à 0,48 (n=11), frappes de 2,48 à 8,39 (n=10), avec un
grand vide entre les deux. Les seuils 1,0 et 1,8 sont placés dans ce vide, avec de la marge pour
une autre vidéo. À re-vérifier sur un autre match ou une autre caméra.

CE QUE LA RÈGLE NE JUGE PAS (et ce que le programme répond dans ces cas) :
  - côté LOINTAIN : le rapport n'y est pas discriminant (la balle s'éloigne) -> "rebond", mais
    marqué "non vérifié". Les frappes du joueur lointain ne sont pas détectées.
  - rebond CACHÉ estimé par le ralentissement dans un trou : pas de mesure "après" -> "rebond",
    marqué "estimé (balle cachée)", avec une plage d'instants.

ALTERNANCE : alertes (jamais de correction silencieuse) quand la suite d'événements est
incohérente : deux événements lointains de suite, deux frappes proches de suite, etc.

DEDANS / DEHORS : à partir de court.json (4 coins cliqués sur CETTE vidéo, à sa résolution).
Verdict "limite" si le contact est à moins de `marge` mètres d'une ligne ; pour un rebond caché,
"limite" aussi si la réponse change sur la plage d'instants possibles.

Usage (PowerShell) :
  python separation.py --csv test30\\video7_ball_1.csv --fps 30 --cache 10 --court court.json
  (ajoutez --double pour un match en double ; sans --court, pas de verdict dedans/dehors)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .balle import Balle
    from .court import Court
    from .filtrer_ball import charger_homographie_court, filtrer_balles
    from .match import afficher_score
    from .f_joueur import valider_par_joueurs
except ImportError:
    _analyse = str(Path(__file__).resolve().parent.parent)
    if _analyse not in sys.path:
        sys.path.insert(0, _analyse)
    import chemins  # noqa: F401  (ajoute models/, analyse/ et les sous-dossiers à sys.path)
    from balle import Balle
    from court import Court
    from filtrer_ball import charger_homographie_court, filtrer_balles
    from match import afficher_score
    from f_joueur import valider_par_joueurs

R_BAS = 1.0          # en dessous : rebond
R_HAUT = 1.8         # au-dessus : frappe
V_MIN = 30.0         # px/s : en dessous, la vitesse "avant" est trop faible pour un rapport
MARGE_M = 0.40       # mètres : zone "limite" autour des lignes (0,25 classait des balles
                    # sur la ligne en "dehors" sur echange.mp4 : Y=-0,28 m et X=+0,36 m)

LARGEUR_DOUBLE = 10.97
LARGEUR_SIMPLE = 8.23
LONGUEUR = 23.77
Y_FILET_M = 11.885          # milieu du court : y < Y_FILET = côté lointain
COULOIR = (LARGEUR_DOUBLE - LARGEUR_SIMPLE) / 2

def _fini(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))

# ---------------------------------------------------------------- petites fonctions
def cote(y_px, y_split=520.0):
    return "proche" if y_px >= y_split else "lointain"


def rapport_vitesses(evt, fps):
    """vitesse après ÷ vitesse avant (dans l'image). nan si inconnu (rebond caché estimé)."""
    vx_ap, vy_ap = evt["vx_apres"], evt["vy_apres"]
    if not (_fini(vx_ap) and _fini(vy_ap)):
        return float("nan")
    v_av = math.hypot(evt["vx_avant"], evt["vy_avant"]) * fps
    if v_av < V_MIN:
        return float("nan")
    return math.hypot(vx_ap, vy_ap) * fps / v_av


def regle_energie(rapport, bas=R_BAS, haut=R_HAUT):
    if not _fini(rapport):
        return "incertain"
    if rapport < bas:
        return "rebond"
    if rapport > haut:
        return "frappe"
    return "incertain"


def classer(evt, fps, y_split=520.0, bas=R_BAS, haut=R_HAUT):
    """Classe un événement. Retourne un dict (type, fiabilité, raison, mesures)."""
    c = cote(evt["y"], y_split)
    r = rapport_vitesses(evt, fps)
    if evt.get("type") == "frappe":
        return {"image": evt["frame"], "cote": c, "type": "frappe",
                "fiabilite": "mesuré (cassure/volée)",
                "raison": "détecté comme frappe/cassure de trajectoire",
                "rapport": r, "x": evt["x"], "y": evt["y"], "cache": bool(evt["cache"]),
                "plage": evt["plage"], "evt": evt}
    if c == "lointain":
        t, fiab, raison = "rebond", "non vérifié (côté lointain)", "règle non applicable au côté lointain"
    elif evt["cache"] and evt["plage"]:
        t, fiab, raison = "rebond", "estimé (balle cachée)", "ralentissement dans un trou de détection"
    else:
        t = regle_energie(r, bas, haut)
        fiab = "mesuré"
        raison = (f"rapport des vitesses {r:.2f}" if _fini(r)
                  else "mesure impossible (vitesse avant trop faible)")
        if t == "incertain" and _fini(r):
            raison += f" entre {bas} et {haut}"
    return {"image": evt["frame"], "cote": c, "type": t, "fiabilite": fiab, "raison": raison,
            "rapport": r, "x": evt["x"], "y": evt["y"], "cache": bool(evt["cache"]),
            "plage": evt["plage"], "evt": evt}


def classifier_evenement(ev, cote_val="proche", fenetre_vx=4):
    vx_av = ev.get("vx_avant", 0.0) or 0.0
    vx_ap = ev.get("vx_apres", 0.0) or 0.0
    saut = ev.get("saut", 0.0) or 0.0
    y_max = ev.get("y_max", False)

    min_vx = 4.5 if cote_val == "lointain" else 2.0
    inversion_x = (
        (vx_av * vx_ap < 0) and (abs(vx_av) > min_vx) and (abs(vx_ap) > min_vx)
    )

    cassure_x = abs(vx_ap - vx_av) > 10.0 and (
        abs(vx_av) < 1.0 or abs(vx_ap) < 1.0 or inversion_x
    )

    # Côté lointain : éviter de classer les sommets d'arc ou rebonds verticaux en frappe
    # sans vraie inversion latérale nette
    if cote_val == "lointain":
        if y_max and inversion_x and saut >= 12.0:
            return "frappe"
        return ev.get("type", "rebond")

    if y_max and (inversion_x or (cassure_x and saut < 15.0)):
        return "frappe"

    return ev.get("type", "rebond")


def est_frappe_retournement(ev, cote_val="proche"):
    vx_av = ev.get("vx_avant", 0.0) or 0.0
    vx_ap = ev.get("vx_apres", 0.0) or 0.0
    vy_av = ev.get("vy_avant", 0.0) or 0.0
    vy_ap = ev.get("vy_apres", 0.0) or 0.0

    v_av = math.hypot(vx_av, vy_av)
    v_ap = math.hypot(vx_ap, vy_ap)

    min_vx = 4.0 if cote_val == "lointain" else 2.5
    inversion_x = (
        (vx_av * vx_ap < 0) and abs(vx_av) > min_vx and abs(vx_ap) > min_vx
    )

    # Retournement actif : plus exigeant côté lointain pour préserver les rebonds rapides
    if cote_val == "lointain":
        frappe_acceleration = (
            (vy_av > 1.0)
            and (vy_ap < -15.0)
            and (v_ap > 22.0)
            and (v_ap > v_av * 2.5)
        )
    else:
        frappe_acceleration = (
            (vy_av > 1.0)
            and (vy_ap < -15.0)
            and (v_ap > 20.0)
            and (v_ap > v_av * 1.45)
        )

    return bool(inversion_x or frappe_acceleration)


def alertes_alternance(classes):
    """Alertes de cohérence sur la suite d'événements (liste de textes). Ne corrige rien."""
    al = []
    cl = sorted(classes, key=lambda c: c["image"])
    for c in cl:
        if c["type"] == "incertain":
            al.append(f"image {c['image']:.0f} : événement incertain ({c['raison']})")
    for a, b in zip(cl[:-1], cl[1:]):
        ia, ib = f"{a['image']:.0f}", f"{b['image']:.0f}"
        if a["cote"] == "lointain" and b["cote"] == "lointain":
            al.append(f"images {ia} et {ib} : deux événements lointains de suite "
                      "(un rebond proche manqué entre les deux ?)")
        elif a["cote"] == "proche" and b["cote"] == "proche":
            if a["type"] == "frappe" and b["type"] == "frappe":
                al.append(f"images {ia} et {ib} : deux frappes proches de suite "
                          "(un rebond proche manqué entre les deux ?)")
            elif a["type"] == "rebond" and b["type"] == "rebond":
                al.append(f"images {ia} et {ib} : deux rebonds proches de suite "
                          "(un événement lointain, ou une frappe, manqué ?)")
    return al


MAX_ECART_DOUBLE_REBOND_S = 1.5  # secondes : écart max entre deux rebonds consécutifs d'un même double rebond
MIN_ECART_DOUBLE_REBOND_S = 0.25  # écart minimal réaliste entre deux rebonds distincts
FENETRE_FRAPPE_APRES_CACHE_S = 0.35  # si une frappe suit un rebond caché trop vite, ce n'est pas un 2e rebond
RETOUR_MAX_S = 2.5                  # une balle en jeu est reprise sous ~2.5 s ; au-delà, point mort
MARGE_DERRIERE_FOND_M = 3.0         # balle localisée à plus de 3 m derrière une ligne de fond : hors de portée

# bornes plausibles de la projection au sol (mètres) : au-delà, c'est une volée ou balle haute mal projetée
Y_MIN_PLAUSIBLE_M = -4.5
Y_MAX_PLAUSIBLE_M = LONGUEUR + 1.5      # 25.27 m : garde les sorties réalistes, filtre les lobs/volées lointaines
X_MIN_PLAUSIBLE_M = -1.5
X_MAX_PLAUSIBLE_M = LARGEUR_DOUBLE + 1.5


def filtrer_volee_projection_aberrante(classes):
    """Reclasse en 'frappe_en_air' les faux rebonds (côté lointain ou proche) dont la
    projection homographique au sol sort de la zone plausible du court."""
    for c in classes:
        c.setdefault("volee_probable", False)
        terrain = c.get("terrain")
        if c.get("type") == "rebond" and isinstance(terrain, dict):
            xm = terrain.get("X")
            ym = terrain.get("Y")
            if _fini(xm) and _fini(ym):
                hors_zone = (
                    ym < Y_MIN_PLAUSIBLE_M
                    or ym > Y_MAX_PLAUSIBLE_M
                    or xm < X_MIN_PLAUSIBLE_M
                    or xm > X_MAX_PLAUSIBLE_M
                )
                if hors_zone:
                    c["type"] = "frappe_en_air"
                    c["volee_probable"] = True
                    terrain["verdict_avant_filtre"] = terrain.get("verdict")
                    terrain["verdict"] = "ignore_volee"


def _rebond_cache_suspect_avant_frappe(cl, b, fps,
                                       min_ecart_s=MIN_ECART_DOUBLE_REBOND_S,
                                       fenetre_frappe_s=FENETRE_FRAPPE_APRES_CACHE_S):
    """Retourne True si 'b' est un rebond caché estimé trop proche d'une frappe suivante
    (cas typique d'une balle masquée juste avant d'être frappée, comme 295.1 -> 302.9)."""
    if not b.get("cache"):
        return False
    for ev in cl:
        if ev["image"] > b["image"] and ev.get("type") == "frappe":
            dt_frappe_s = (ev["image"] - b["image"]) / fps
            if dt_frappe_s <= fenetre_frappe_s:
                return True
    return False


def detecter_doubles_rebonds(classes, fps, max_ecart_s=MAX_ECART_DOUBLE_REBOND_S,
                             min_ecart_s=0.60):
    """Détecte les doubles rebonds visibles (deux rebonds consécutifs du même côté
    dans un délai court, hors côté lointain où la distinction frappe/rebond est ambiguë)."""
    cl = sorted(classes, key=lambda c: c["image"])
    for c in cl:
        c.setdefault("double_rebond", False)
        c.setdefault("faute_point", False)
        c.setdefault("motif_faute", None)

    doubles = []
    for a, b in zip(cl[:-1], cl[1:]):
        if a.get("cote") == "lointain" or b.get("cote") == "lointain":
            continue
        est_rebond_a = (
            a.get("type") == "rebond"
            and (a.get("evt") or {}).get("type") != "frappe"
            and "frappe" not in (a.get("fiabilite") or "")
        )
        est_rebond_b = (
            b.get("type") == "rebond"
            and (b.get("evt") or {}).get("type") != "frappe"
            and "frappe" not in (b.get("fiabilite") or "")
        )
        if est_rebond_a and est_rebond_b and a["cote"] == b["cote"]:
            dt_s = (b["image"] - a["image"]) / fps
            frappe_entre = any(
                ev.get("type") in ("frappe", "frappe_en_air")
                and a["image"] < ev["image"] < b["image"]
                for ev in cl
            )
            if min_ecart_s <= dt_s <= max_ecart_s and not frappe_entre:
                if a.get("cache") or b.get("cache"):
                    a["double_rebond_a_verifier"] = True
                    b["double_rebond_a_verifier"] = True
                    continue
                if _rebond_cache_suspect_avant_frappe(cl, b, fps):
                    continue
                verdict_b = b["terrain"]["verdict"] if b.get("terrain") else None
                a["double_rebond"] = True
                b["double_rebond"] = True
                b["faute_point"] = True
                b["motif_faute"] = "double rebond"
                doubles.append({
                    "cote": b["cote"],
                    "rebond_1": a["image"],
                    "rebond_2": b["image"],
                    "rebond_2_visible": True,
                    "ecart_s": round(dt_s, 2),
                    "terrain_rebond_2": verdict_b,
                    "faute": True,
                })

    return doubles

def detecter_double_rebond_sol(classes, df_ball, fps, max_s=1.5, min_s=0.25,
                               hauteur_px=1080.0):
    """Détecte un second contact au sol amorti après un rebond : max local de y
    (point bas de la trajectoire) suivi d'une remontée, sans frappe intermédiaire.
    La cassure de vitesse est trop faible pour detecter_rebonds, d'où ce scan direct."""
    if df_ball is None or df_ball.empty:
        return []
    vis = df_ball[df_ball["visible"] == 1].sort_values("frame").reset_index(drop=True)
    fr = vis["frame"].to_numpy()
    xs = vis["x"].to_numpy()
    ys = vis["y"].to_numpy()
    if len(fr) < 5:
        return []

    frames_frappe = []
    for c in classes:
        t = c.get("type", "")
        if "frappe" not in t:
            continue
        if (c.get("terrain") or {}).get("verdict") == "ignore_volee":
            continue  # projection aberrante : pas un contact réel
        if t == "frappe_en_air" and not (c.get("validation_joueur") or "").startswith("frappe_validee"):
            continue  # volée/smash non confirmée par la boîte joueur : pas un contact fiable
        frames_frappe.append(float(c["image"]))
    out = []
    for c in classes:
        if c.get("type") != "rebond" or c.get("double_rebond"):
            continue
        if (c.get("evt") or {}).get("type") == "frappe" or "frappe" in (c.get("fiabilite") or ""):
            continue
        # Le 1er événement doit être un vrai contact au sol : pas de forte
        # accélération horizontale après (signature d'une frappe mal classée,
        # ex. impact de service).
        # Ces mesures ne sont fiables qu'au côté proche : côté lointain la balle
        # est trop petite/lointaine (vitesses en px minuscules, règle d'énergie
        # « non applicable » dans classer()) -> on ne filtre pas.
        # Un rebond « caché » (estimé dans un trou de détection) reste candidat :
        # le 2e contact peut justement être hors champ, invisible pour le scan.
        if c.get("cote") != "lointain":
            ev0 = c.get("evt") or {}
            vx_av0 = ev0.get("vx_avant")
            vx_ap0 = ev0.get("vx_apres")
            if _fini(vx_av0) and _fini(vx_ap0) and abs(vx_ap0) > abs(vx_av0) + 8.0:
                continue
        # la règle d'énergie n'est pas fiable côté lointain (vitesses en px minuscules,
        # cf. classer() : « règle non applicable au côté lointain ») : on ne l'applique
        # qu'au côté proche où elle a un sens
        if c.get("cote") != "lointain" and _fini(c.get("rapport")) and c["rapport"] >= R_HAUT:
            continue
        # Si le 1er rebond est déjà dehors, c'est une faute simple, pas un double rebond
        terrain0 = c.get("terrain")
        if isinstance(terrain0, dict) and terrain0.get("verdict") == "dehors":
            continue
        # Idem si la balle est sortie latéralement après le rebond : le premier
        # contact était déjà dehors, pas de second rebond à chercher.
        if c.get("balle_dehors_apres_rebond"):
            continue
        f0 = float(c["image"])
        idx = np.where((fr > f0 + min_s * fps - 4) & (fr <= f0 + max_s * fps))[0]
        # peu de frames visibles possibles (occlusion) : le scan de pic en a
        # besoin, mais le fallback « sortie hors champ » se contente de la tendance
        if len(idx) < 3:
            continue
        wy = ys[idx]
        wf = fr[idx]
        for k in range(2, len(wy) - 2):
            # le contact doit rester apres le delai minimum (le -4 ne sert
            # qu'a donner du contexte aux comparaisons wy[k-2], wy[k-1])
            if wf[k] <= f0 + min_s * fps:
                continue
            # max local de y = contact au sol (la balle est au plus bas de l'image)
            if not (wy[k] >= wy[k - 1] and wy[k] >= wy[k + 1] and wy[k] > wy[k - 2] and wy[k] > wy[k + 2]):
                continue
            f2 = float(wf[k])
            if any(f0 < ff <= f2 + 3.0 for ff in frames_frappe):
                break
            # la balle doit repartir vers le haut (y diminue) d'au moins 2 px
            apres = wy[k + 1:min(len(wy), k + 7)]
            if not (len(apres) and (wy[k] - float(apres.min())) >= 2.0):
                continue
            # double rebond = la balle reste près du sol entre les deux contacts :
            # elle ne doit pas être remontée haut (sinon c'est le prochain coup)
            y_max_sol = float(wy[:k + 1].min())
            if wy[k] - y_max_sol > 60.0:
                continue
            # et elle arrive doucement au second contact : une balle rapide
            # vient d'être frappée (frappe non détectée), pas d'un double rebond
            j = np.where((fr >= f2 - 4) & (fr <= f2 - 1))[0]
            if len(j) >= 2:
                dt_a = float(fr[j[-1]] - fr[j[0]])
                if dt_a > 0:
                    v_arr = float(np.hypot(
                        (xs[j[-1]] - xs[j[0]]) / dt_a,
                        (ys[j[-1]] - ys[j[0]]) / dt_a))
                    if v_arr > 15.0:
                        break
            c["double_rebond"] = True
            c["faute_point"] = True
            c["motif_faute"] = "double rebond (second contact amorti)"
            out.append({
                "cote": c.get("cote"),
                "rebond_1": f0,
                "rebond_2": f2,
                "rebond_2_visible": True,
                "ecart_s": round((f2 - f0) / fps, 2),
                "amorti": True,
                "faute": True,
            })
            break
        else:
            # Pas de second contact visible : si la balle sort vers le bas de l'image
            # en roulement (y croissant, jamais de remontée > 20 px, jusqu'au bord
            # ou fin des détections) sans frappe intermédiaire, le second rebond
            # s'est produit hors champ -> double rebond.
            y0 = float(ys[idx][0])
            if float(wy[-1]) < 0.72 * hauteur_px:
                continue
            if float(wy.min()) < y0 - 20.0:
                continue  # la balle est remontée : ce n'est pas une sortie en roulette
            if any(f0 < ff <= float(wf[-1]) + 3.0 for ff in frames_frappe):
                continue
            c["double_rebond"] = True
            c["faute_point"] = True
            c["motif_faute"] = "double rebond (sortie hors champ)"
            out.append({
                "cote": c.get("cote"),
                "rebond_1": f0,
                "rebond_2": None,
                "rebond_2_visible": False,
                "ecart_s": round((float(wf[-1]) - f0) / fps, 2),
                "hors_champ": True,
                "faute": True,
            })
    return out


# ---------------------------------------------------------------- court et verdict
class _Court:
    """Homographie pixels -> mètres lue dans court.json ({"kind", "coins_px"}), mêmes formules
    que votre classe Court. Tout objet ayant pixel_to_court([[x, y]]) -> [[X, Y]] convient."""

    def __init__(self, coins_px, kind="doubles"):
        import cv2
        x0, x1 = (0.0, LARGEUR_DOUBLE) if kind == "doubles" else (COULOIR, COULOIR + LARGEUR_SIMPLE)
        dst = np.float32([[x0, 0], [x1, 0], [x1, LONGUEUR], [x0, LONGUEUR]])
        self._cv2 = cv2
        self.H = cv2.getPerspectiveTransform(np.float32(coins_px), dst)

    def pixel_to_court(self, pts):
        p = np.float32(pts).reshape(-1, 1, 2)
        return self._cv2.perspectiveTransform(p, self.H).reshape(-1, 2)


def charger_court(chemin):
    with open(chemin) as fh:
        d = json.load(fh)
    return _Court(d["coins_px"], d.get("kind", "doubles"))


def distance_au_bord(X, Y, simple=True):
    """Distance (m) du point au bord du court : > 0 dedans, < 0 dehors."""
    x0, x1 = (COULOIR, COULOIR + LARGEUR_SIMPLE) if simple else (0.0, LARGEUR_DOUBLE)
    return min(X - x0, x1 - X, Y - 0.0, LONGUEUR - Y)


def _verdict_d(d, marge):
    return "dedans" if d > marge else ("dehors" if d < -marge else "limite")


def verdict_terrain(court, c, simple=True, marge=MARGE_M):
    """Position en mètres + verdict pour un rebond. Pour un rebond caché estimé, on évalue
    aussi aux deux bouts de la plage d'instants : si la réponse change, "limite"."""
    X, Y = court.pixel_to_court([[c["x"], c["y"]]])[0]
    d = distance_au_bord(X, Y, simple)
    v = _verdict_d(d, marge)
    if c["plage"] is not None:
        e = c["evt"]
        ts = e["frame"]
        for t in c["plage"]:
            px = e["x"] + e["vx_avant"] * (t - ts)
            py = e["y"] + e["vy_avant"] * (t - ts)
            Xb, Yb = court.pixel_to_court([[px, py]])[0]
            if _verdict_d(distance_au_bord(Xb, Yb, simple), marge) != v:
                v = "limite"
    return {"X": float(X), "Y": float(Y), "distance_bord_m": float(d), "verdict": v}


# ---------------------------------------------------------------- repérage sortie de champ
LARGEUR_IMAGE_PX = 1910.0   # double_faute.mp4 (adapter selon la vidéo)
HAUTEUR_IMAGE_PX = 1080.0
MARGE_BORD_IMAGE_PX = 40.0


def _points_balle_entre(balle, frame_debut, frame_fin=None):
    """Récupère les détections de la balle entre frame_debut (exclu) et frame_fin
    (inclus si fourni, sinon sans borne haute) si l'objet Balle les expose."""
    if balle is None:
        return []
    for attr in ("positions", "detections", "points", "df", "data"):
        src = getattr(balle, attr, None)
        if src is None:
            continue
        try:
            # Cas DataFrame pandas (colonnes frame, x, y)
            if hasattr(src, "iterrows"):
                pts = []
                for _, row in src.iterrows():
                    f = row.get("frame", row.get("image"))
                    x = row.get("x")
                    y = row.get("y")
                    if f is not None and x is not None and y is not None and float(f) > frame_debut \
                            and (frame_fin is None or float(f) <= frame_fin):
                        pts.append((float(f), float(x), float(y)))
                return sorted(pts, key=lambda p: p[0])
            # Cas liste/itérable de dicts ou tuples
            pts = []
            for item in src:
                if isinstance(item, dict):
                    f = item.get("frame", item.get("image"))
                    x, y = item.get("x"), item.get("y")
                elif isinstance(item, (list, tuple)) and len(item) >= 3:
                    f, x, y = item[0], item[1], item[2]
                else:
                    continue
                if _fini(f) and _fini(x) and _fini(y) and float(f) > frame_debut \
                        and (frame_fin is None or float(f) <= frame_fin):
                    pts.append((float(f), float(x), float(y)))
            return sorted(pts, key=lambda p: p[0])
        except Exception:
            continue
    # Cas objet Balle : attributs frames / x / y (tableaux numpy)
    try:
        frames, xs, ys = balle.frames, balle.x, balle.y
        return sorted(
            ((float(f), float(x), float(y)) for f, x, y in zip(frames, xs, ys)
             if float(f) > frame_debut and (frame_fin is None or float(f) <= frame_fin)),
            key=lambda p: p[0],
        )
    except Exception:
        return []


def _proche_bord_image(x, y, largeur=LARGEUR_IMAGE_PX, hauteur=HAUTEUR_IMAGE_PX, marge=MARGE_BORD_IMAGE_PX):
    """Vérifie si une position pixel (x, y) est hors cadre ou proche d'un bord de l'image."""
    if not (_fini(x) and _fini(y)):
        return False
    return (
        x <= marge
        or x >= largeur - marge
        or y <= marge
        or y >= hauteur - marge
    )

def _frappe_reel(c):
    """Vrai si l'événement est un vrai contact de raquette : une « frappe » mesurée,
    ou une « frappe_en_air » confirmée par la boîte joueur (et pas une projection
    aberrante). Une volée/smash non validée ne compte pas comme retour."""
    t = c.get("type", "")
    if t == "frappe":
        return True
    if t == "frappe_en_air":
        return ((c.get("validation_joueur") or "").startswith("frappe_validee")
                and (c.get("terrain") or {}).get("verdict") != "ignore_volee")
    return False


def verifier_rebond_sans_frappe_sortie_champ(
    classes,
    fps,
    balle=None,
    largeur_px=LARGEUR_IMAGE_PX,
    hauteur_px=HAUTEUR_IMAGE_PX,
    marge_px=MARGE_BORD_IMAGE_PX,
    max_fin_s=2.5,
    max_delai_reprise_s=1.8,
    court=None,
):
    """Marque et signale comme faute probable (2e rebond non visible / hors champ)
    un rebond valide ('dedans' / 'limite') sans frappe suivante lorsque la balle
    sort près d'un bord, s'arrête en fin de séquence, ou repart depuis le côté
    proche vers le côté lointain sans frappe proche intermédiaire."""
    cl = sorted(classes, key=lambda c: c["image"])
    for c in cl:
        c.setdefault("rebond_sans_frappe_sortie_champ", False)
        c.setdefault("rebond_2_non_visible", False)
        c.setdefault("balle_dehors_apres_rebond", False)
        c.setdefault("double_rebond", False)
        c.setdefault("faute_point", False)
        c.setdefault("motif_faute", None)

    max_frame = None
    if balle is not None and hasattr(balle, "frames") and len(balle.frames) > 0:
        max_frame = float(max(balle.frames))

    for idx, c in enumerate(cl):
        if c.get("type") != "rebond":
            continue
        terrain = c.get("terrain") or {}
        if terrain.get("verdict") not in ("dedans", "limite"):
            continue

        # Double rebond « non renvoyé » côté lointain : aucune frappe réelle ni
        # changement de camp avant la fin du point, et la balle est revue pour la
        # dernière fois très loin derrière la ligne de fond en montant encore ->
        # personne ne pouvait la reprendre, le 2e rebond a eu lieu hors champ.
        if c.get("cote") == "lointain" and court is not None and balle is not None:
            frappe_ou_camp_change = False
            deuxieme_rebond_visible = False
            fin = c["image"] + RETOUR_MAX_S * fps
            for ev in cl[idx + 1:]:
                if ev.get("type") == "service" or ev.get("source") == "service":
                    fin = min(fin, float(ev["image"]))
                    break
                if ev["image"] > fin:
                    break
                if _frappe_reel(ev):
                    frappe_ou_camp_change = True
                    break
                if ev.get("type") == "rebond":
                    if ev.get("cote") != c.get("cote"):
                        frappe_ou_camp_change = True   # la balle a changé de camp
                    else:
                        deuxieme_rebond_visible = True  # 2e rebond visible : géré ailleurs
                    break
            if not frappe_ou_camp_change and not deuxieme_rebond_visible:
                pts = _points_balle_entre(balle, c["image"], fin)
                if len(pts) >= 2:
                    # premier segment continu après le rebond (trou > 12 img = autre balle)
                    seg = [pts[0]]
                    for p in pts[1:]:
                        if p[0] - seg[-1][0] > 12:
                            break
                        seg.append(p)
                    proj = [court.pixel_to_court([[px, py]])[0] for _, px, py in seg]
                    X_d, Y_d = proj[-1]
                    # sortie latérale franche : la balle finit sa course visible
                    # hors des lignes -> balle dehors, pas un second rebond
                    if X_d < -1.0 or X_d > LARGEUR_DOUBLE + 1.0:
                        c["balle_dehors_apres_rebond"] = True
                        c["statut_rebond"] = "rebond_valide_sortie_champ"
                        continue
                    # dernière localisation avant le trou : derrière la ligne de
                    # fond et encore en montée (vy_px < 0) = balle partie, pas de retour
                    _, px_d, py_d = seg[-1]
                    _, px_p, py_p = seg[-2] if len(seg) >= 2 else (seg[-1][0] - 1, *seg[-1][1:])
                    if (Y_d < -MARGE_DERRIERE_FOND_M
                            and py_d <= py_p):
                        c["rebond_sans_frappe_sortie_champ"] = True
                        c["rebond_2_non_visible"] = True
                        c["double_rebond"] = True
                        c["faute_point"] = True
                        c["motif_faute"] = "double rebond (non renvoyé)"
                        c["statut_rebond"] = "rebond_valide_sans_frappe_sortie_champ"
                        continue

        suivant = cl[idx + 1] if idx + 1 < len(cl) else None

        # S'il y a une frappe après avant le prochain événement, ce n'est pas un rebond non renvoyé
        if suivant is not None and suivant.get("type") in ("frappe", "frappe_en_air"):
            continue

        # Événement suivant du même côté qui n'est pas une frappe -> géré par detecter_doubles_rebonds
        if suivant is not None and suivant.get("cote") == c.get("cote"):
            continue

        pts_apres = _points_balle_entre(
            balle, c["image"], suivant["image"] if suivant else None
        )

        sortie_bord = False
        if pts_apres:
            sortie_bord = any(
                _proche_bord_image(px, py, largeur_px, hauteur_px, marge_px)
                for _, px, py in pts_apres
            )
        elif suivant is None:
            sortie_bord = True

        fin_proche_clip = (
            max_frame is not None and ((max_frame - c["image"]) / fps) <= max_fin_s
        )

        # Uniquement depuis le côté 'proche' : si un rebond proche est suivi très vite
        # d'un événement côté 'lointain' sans frappe proche et près du bord
        reprise_autre_cote_sans_frappe = False
        if (
            c.get("cote") == "proche"
            and suivant is not None
            and suivant.get("cote") == "lointain"
        ):
            dt_s = (suivant["image"] - c["image"]) / fps
            if 0.35 <= dt_s <= max_delai_reprise_s and sortie_bord:
                reprise_autre_cote_sans_frappe = True

        if (sortie_bord and (fin_proche_clip or suivant is None)) or reprise_autre_cote_sans_frappe:
            c["rebond_sans_frappe_sortie_champ"] = True
            c["rebond_2_non_visible"] = True
            c["double_rebond"] = True
            c["faute_point"] = True
            c["motif_faute"] = "double rebond (2e hors champ / non visible)"
            c["statut_rebond"] = "rebond_valide_sans_frappe_sortie_champ"

    return cl


def detecter_frappe_balle_dehors(classes, balle, court, fps,
                                 fenêtre_s=3.0, trou_max=12, pas_max=20,
                                 marge_sortie_m=0.5):
    """Frappe suivie d'un silence total puis d'une sortie de balle hors court :
    la balle a été frappée à côté sans retour -> point perdu pour le frappeur.
    On extrapole la vitesse de la trajectoire visible après la frappe ; une
    sortie en profondeur n'est retenue que si la balle descend (projection sol
    fiable), les sorties latérales sont toujours plausibles."""
    if balle is None or court is None:
        return
    cl = sorted(classes, key=lambda c: c["image"])
    for idx, c in enumerate(cl):
        c.setdefault("balle_dehors_apres_frappe", False)
        if not _frappe_reel(c):
            continue
        # borne haute : prochain événement réel ou service, sinon +fenêtre_s
        fin = c["image"] + fenêtre_s * fps
        point_continue = False
        for ev in cl[idx + 1:]:
            if ev.get("type") == "service" or ev.get("source") == "service":
                fin = min(fin, float(ev["image"]))
                break
            if ev["image"] > fin:
                break
            if _frappe_reel(ev) or ev.get("type") == "rebond":
                point_continue = True      # l'échange a continué : pas une sortie sèche
                break
        if point_continue:
            continue
        pts = _points_balle_entre(balle, c["image"], fin)
        if len(pts) < 3:
            continue
        # premier segment continu de visibilité après la frappe
        seg = [pts[0]]
        for p in pts[1:]:
            if p[0] - seg[-1][0] > trou_max:
                break
            seg.append(p)
        if len(seg) < 3:
            continue
        # vitesse (px/frame) sur les 6 derniers points du segment
        k = min(6, len(seg))
        fr = np.array([p[0] for p in seg[-k:]]) - seg[-1][0]
        xs = np.array([p[1] for p in seg[-k:]], dtype=float)
        ys = np.array([p[2] for p in seg[-k:]], dtype=float)
        if np.ptp(fr) < 1:
            continue
        vx = float(np.polyfit(fr, xs, 1)[0])
        vy = float(np.polyfit(fr, ys, 1)[0])
        # extrapolation image par image : on cherche la première sortie du court
        x_last, y_last = seg[-1][1], seg[-1][2]
        sortei = False
        for pas in range(1, pas_max + 1):
            xp, yp = x_last + vx * pas, y_last + vy * pas
            X, Y = court.pixel_to_court([[xp, yp]])[0]
            if X < -marge_sortie_m or X > LARGEUR_DOUBLE + marge_sortie_m:
                sortei = True                       # sortie latérale : toujours crédible
                break
            if vy > 0 and (Y < -marge_sortie_m or Y > LONGUEUR + marge_sortie_m):
                sortei = True                       # sortie en profondeur, balle qui descend
                break
        if sortei:
            c["balle_dehors_apres_frappe"] = True
            c["motif_balle_dehors"] = "balle dehors après la frappe (sortie sans retour)"


def resolution_auto(csv_path, court_json=None):
    """Trouve (largeur, hauteur) sans paramètre :
       1) court.json ("largeur", "hauteur"), 2) la vidéo qui porte le nom du CSV,
       3) valeurs par défaut (avec avertissement)."""
    if court_json:
        try:
            with open(court_json) as fh:
                d = json.load(fh)
            if d.get("largeur") and d.get("hauteur"):
                return float(d["largeur"]), float(d["hauteur"])
        except Exception:
            pass
    # video7_ball_clean.csv -> video7 ; double_r1_ball.csv -> double_r1
    nom = Path(csv_path).stem
    for suf in ("_clean", "_ball"):
        nom = nom.replace(suf, "")
    dossiers = [Path(csv_path).parent, Path(csv_path).parent.parent, Path.cwd()]
    dossiers += [d / "video_test" for d in dossiers]
    for dos in dossiers:
        for ext in (".mp4", ".avi", ".mov", ".mkv"):
            p = dos / (nom + ext)
            if p.exists():
                import cv2
                cap = cv2.VideoCapture(str(p))
                w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                cap.release()
                if w > 0 and h > 0:
                    return float(w), float(h)
    print(f"ATTENTION : résolution introuvable, valeurs par défaut "
          f"{LARGEUR_IMAGE_PX:.0f}x{HAUTEUR_IMAGE_PX:.0f}")
    return LARGEUR_IMAGE_PX, HAUTEUR_IMAGE_PX


# ---------------------------------------------------------------- assemblage
def _a_contact_sol_entre(df_ball, f_debut, f_fin, marge_px=2.5):
    """True si la balle touche le sol (pic local de y_px) strictement entre
    f_debut et f_fin — signature d'un second rebond, pas d'une frappe amortie."""
    if df_ball is None or df_ball.empty:
        return False
    seg = df_ball[(df_ball["frame"] > f_debut) & (df_ball["frame"] < f_fin)] \
        .sort_values("frame")
    ys = seg["y"].astype(float).values
    for i in range(1, len(ys) - 1):
        if ys[i] >= ys[i - 1] + marge_px and ys[i] >= ys[i + 1] + marge_px:
            return True
    return False


def _a_deja_frappe_entre(classes, f_debut, f_fin):
    """Retourne True si une 'frappe' existe déjà strictement entre f_debut et f_fin."""
    for c in classes:
        if c.get("type") == "frappe":
            fr = c.get("image", -1)
            if f_debut < fr < f_fin:
                return True
    return False


def detecter_frappe_amortie_entre(df_ball, f_debut, f_fin, fps=30.0, cote="lointain", y_split=None):
    """Cherche une frappe amortie / courte uniquement quand aucune frappe normale
    n'a été détectée entre f_debut et f_fin."""
    if df_ball is None or df_ball.empty:
        return None

    vis = df_ball[df_ball["visible"] == 1].sort_values("frame").reset_index(drop=True)
    seg = vis[(vis["frame"] > f_debut) & (vis["frame"] < f_fin)].copy()
    if len(seg) < 5:
        return None

    seg["dt"] = seg["frame"].diff()
    seg["dx"] = seg["x"].diff()
    seg["dy"] = seg["y"].diff()
    seg["vx"] = seg["dx"] / seg["dt"]
    seg["vy"] = seg["dy"] / seg["dt"]
    seg["v"] = np.hypot(seg["vx"], seg["vy"])

    meilleur = None
    rows = seg.reset_index(drop=True)
    for i in range(2, len(rows) - 2):
        r = rows.iloc[i]
        fr = float(r["frame"])
        if (fr - f_debut) / fps < 0.25 or (f_fin - fr) / fps < 0.25:
            continue
        if cote == "lointain" and y_split is not None and float(r["y"]) >= y_split:
            continue

        av = rows.iloc[max(0, i - 2):i]
        ap = rows.iloc[i + 1:min(len(rows), i + 3)]
        if av.empty or ap.empty:
            continue

        vx_av = float(av["vx"].mean())
        vx_ap = float(ap["vx"].mean())
        vy_av = float(av["vy"].mean())
        vy_ap = float(ap["vy"].mean())
        v_av = float(av["v"].mean())
        v_ap = float(ap["v"].mean())

        if not (np.isfinite(vx_av) and np.isfinite(vx_ap) and np.isfinite(v_av) and np.isfinite(v_ap)):
            continue

        # Amortie : vitesse modérée/ralentie après l'impact
        amortie_lente = v_ap < 15.0 and v_ap <= v_av * 1.05

        # Chute ou inversion de vx, ou inflexion verticale marquée
        chute_ou_inversion_vx = (
            (vx_av * vx_ap <= 0 and (abs(vx_av) > 1.0 or abs(vx_ap) > 1.0))
            or (abs(vx_av) > 1.5 and abs(vx_ap) < 0.35 * abs(vx_av))
        )
        inflexion_vy = abs(vy_ap - vy_av) > 7.0

        # La balle descend doucement avant la touche et ne repart pas vers le haut
        descente_douce = -10.0 < vy_av < -2.0
        amortie_verticale = -7.0 <= vy_ap <= 1.0

        if (amortie_lente and (chute_ou_inversion_vx or inflexion_vy)
                and descente_douce and amortie_verticale):
            score = abs(vx_av - vx_ap) + abs(vy_ap - vy_av) * 0.5
            if meilleur is None or score > meilleur[0]:
                meilleur = (score, fr, float(r["x"]), float(r["y"]), vx_av, vy_av, vx_ap, vy_ap)

    if meilleur is None:
        return None

    _, f_hit, x_px, y_px, vx_av, vy_av, vx_ap, vy_ap = meilleur
    return {
        "image": f_hit,
        "t": f_hit / fps,
        "cote": cote,
        "type": "frappe",
        "rapport": 1.0,
        "fiabilite": "mesuré (frappe amortie)",
        "secours_amortie": True,
        "raison": "amortie détectée en secours (pas de frappe normale)",
        "terrain": None,
        "evt": {
            "frame": f_hit,
            "x": x_px,
            "y": y_px,
            "vx_avant": vx_av,
            "vy_avant": vy_av,
            "vx_apres": vx_ap,
            "vy_apres": vy_ap,
        },
    }


def _estimer_vy_autour(df_ball, frame_evt, fps=30.0, fenetre_s=0.12):
    """Calcule la vitesse verticale moyenne avant et après frame_evt en px/frame."""
    if df_ball is None or df_ball.empty:
        return None, None
    vis = df_ball[df_ball["visible"] == 1].sort_values("frame").reset_index(drop=True)
    df_w = max(2, int(round(fenetre_s * fps)))

    av = vis[(vis["frame"] >= frame_evt - df_w * 2) & (vis["frame"] <= frame_evt - 1)]
    ap = vis[(vis["frame"] >= frame_evt + 1) & (vis["frame"] <= frame_evt + df_w * 2)]

    vy_av = None
    vy_ap = None
    if len(av) >= 2:
        dt = float(av["frame"].iloc[-1] - av["frame"].iloc[0])
        if dt > 0:
            vy_av = float(av["y"].iloc[-1] - av["y"].iloc[0]) / dt
    if len(ap) >= 2:
        dt = float(ap["frame"].iloc[-1] - ap["frame"].iloc[0])
        if dt > 0:
            vy_ap = float(ap["y"].iloc[-1] - ap["y"].iloc[0]) / dt
    return vy_av, vy_ap


def corriger_cotes_par_trajectoire(classes, df_ball=None, fps=30.0, y_filet=11.885, y_split=520.0):
    """Corrige les côtés incohérents d'après la trajectoire (vy) et la position Y
    relative au filet, en préservant les retombées au filet du même camp."""
    if not classes:
        return classes

    evts = sorted(classes, key=lambda c: c["image"])
    for i, ev in enumerate(evts):
        etype = ev.get("type", "")
        cote_actuel = ev.get("cote")
        fr = float(ev.get("image", 0.0))

        # 1. Cas d'une frappe : vérifier la cohérence avec l'événement précédent / suivant
        if "frappe" in etype:
            prev_ev = evts[i - 1] if i > 0 else None
            next_ev = evts[i + 1] if i + 1 < len(evts) else None
            vy_av, vy_ap = _estimer_vy_autour(df_ball, fr, fps=fps)

            # Si le rebond juste avant était côté 'proche' et qu'il n'y a pas eu de frappe adverse,
            # la frappe suivante vient du camp 'lointain' (balle montant vers le haut, vy_av < 0)
            if prev_ev and prev_ev.get("type") == "rebond" and prev_ev.get("cote") == "proche":
                y_evt = ev.get("y")
                loin_du_filet = y_evt is None or float(y_evt) < y_split + 150.0
                if vy_av is not None and vy_av < -1.5 and cote_actuel == "proche" and loin_du_filet:
                    ev["cote"] = "lointain"
                    ev["raison"] = (ev.get("raison") or "") + " | corrigé côté par trajectoire (montée)"

            # Si la frappe est collée à une autre frappe du même camp (< 0.35 s)
            if prev_ev and "frappe" in prev_ev.get("type", "") and cote_actuel == prev_ev.get("cote"):
                if (fr - prev_ev["image"]) / fps < 0.35:
                    if vy_ap is not None and abs(vy_ap) > 2.0:
                        ev["cote"] = "proche" if vy_ap > 0 else "lointain"

        # 2. Cas d'un rebond : vérifier Y par rapport au filet, hors zone filet étroite
        elif etype == "rebond":
            y_m = None
            terrain = ev.get("terrain")
            if isinstance(terrain, dict):
                y_m = terrain.get("Y")
            if y_m is None and isinstance(ev.get("evt"), dict):
                y_m = ev["evt"].get("Y")
            if y_m is not None:
                y_m = float(y_m)
                # Zone proche du filet (±0.35 m) : garder le côté si c'est une faute de filet
                # après une frappe du même camp (ex. 1255.6 à Y=11.93 m après frappe lointain)
                dans_zone_filet = abs(y_m - y_filet) <= 0.35
                prev_frappe = None
                for j in range(i - 1, -1, -1):
                    if "frappe" in evts[j].get("type", ""):
                        prev_frappe = evts[j]
                        break

                faute_filet_meme_camp = (
                    dans_zone_filet
                    and prev_frappe is not None
                    and prev_frappe.get("cote") == cote_actuel
                    and (fr - prev_frappe["image"]) / fps < 2.0
                )

                if not faute_filet_meme_camp:
                    cote_geo = "lointain" if y_m < y_filet else "proche"
                    if cote_actuel != cote_geo:
                        ev["cote"] = cote_geo
                        ev["raison"] = (ev.get("raison") or "") + f" | corrigé côté par Y={y_m:.2f}m"

    return evts


def separer(evenements, fps, y_split=520.0, court=None, simple=True, marge=MARGE_M,
            max_ecart_double_s=MAX_ECART_DOUBLE_REBOND_S, balle=None,
            largeur_px=LARGEUR_IMAGE_PX, hauteur_px=HAUTEUR_IMAGE_PX,
            df_joueurs=None, rapport_joueurs=None):
    """evenements : sortie de Balle.detecter_rebonds. Retourne (liste classée, alertes, doubles)."""
    classes = [classer(e, fps, y_split) for e in sorted(evenements, key=lambda e: e["frame"])]
    # Reclasse en 'frappe' les événements côté 'lointain' qui arrivent après un
    # rebond 'proche' ou qui montrent une reprise/cassure nette (ex. 528.4)
    for idx, c in enumerate(classes):
        if c["type"] == "rebond" and c["cote"] == "lointain":
            ev = c["evt"]
            vx_av = ev.get("vx_avant", 0.0) or 0.0
            vx_ap = ev.get("vx_apres", 0.0) or 0.0
            vy_ap = ev.get("vy_apres")
            prev = classes[idx - 1] if idx > 0 else None
            suit_rebond_proche = (
                prev is not None
                and prev.get("cote") == "proche"
                and prev.get("type") == "rebond"
                and 0.25 <= ((c["image"] - prev["image"]) / fps) <= 1.5
            )
            inversion_x = (
                (vx_av * vx_ap < 0) and abs(vx_av) > 1.5 and abs(vx_ap) > 1.5
            )
            reprise_lointain = _fini(vy_ap) and vy_ap < -4.0
            # Rebond "mou" : la balle change à peine de direction verticalement
            # (|vy| < 5 des deux côtés) — signature d'une frappe, pas d'un vrai rebond.
            vy_av = ev.get("vy_avant")
            rebond_mou = (
                _fini(vy_av) and _fini(vy_ap)
                and abs(vy_av) < 5.0 and abs(vy_ap) < 5.0
            )
            if (suit_rebond_proche and (inversion_x or reprise_lointain)) or rebond_mou:
                c["type"] = "frappe"
                c["fiabilite"] = "mesuré (frappe lointain)"
                c["raison"] = "frappe / reprise côté lointain après échange"
    for c in classes:
        if c["type"] in ("rebond", "incertain") and (
            classifier_evenement(c["evt"], cote_val=c["cote"]) == "frappe"
            or est_frappe_retournement(c["evt"], cote_val=c["cote"])
        ):
            c["type"] = "frappe"
            c["fiabilite"] = "mesuré (inversion/frappe)"
            c["raison"] = "inversion latérale ou retournement net de trajectoire"
    # Reclasse les 'incertain' en frappe quand la vitesse repart nettement
    for c in classes:
        ev = c["evt"]
        vy_ap = ev.get("vy_apres")
        vx_av = ev.get("vx_avant", 0.0) or 0.0
        vx_ap = ev.get("vx_apres", 0.0) or 0.0

        v_av = (
            math.hypot(ev["vx_avant"], ev["vy_avant"])
            if _fini(ev.get("vx_avant")) and _fini(ev.get("vy_avant"))
            else 0.0
        )
        v_ap = (
            math.hypot(vx_ap, vy_ap) if (_fini(vx_ap) and _fini(vy_ap)) else 0.0
        )

        reprise_frappe = (
            _fini(vy_ap) and vy_ap < -6.0 and v_ap > max(v_av * 2.0, 10.0)
        ) or (
            (vx_av * vx_ap < 0) and abs(vx_av) > 2.0 and abs(vx_ap) > 2.0 and v_ap > 8.0
        )

        if c["type"] == "incertain" and reprise_frappe:
            c["type"] = "frappe"
            c["fiabilite"] = "mesuré (reprise / frappe)"
            c["raison"] = "reprise nette après vitesse avant faible"

    df_ball = None
    if balle is not None and hasattr(balle, "frames"):
        df_ball = pd.DataFrame({
            "frame": balle.frames.astype(int),
            "x": balle.x.astype(float),
            "y": balle.y.astype(float),
            "visible": 1,
        })

    # Secours : frappe amortie manquée entre deux événements espacés sans frappe
    if df_ball is not None:
        cl0 = sorted(classes, key=lambda c: c["image"])
        ajouts = []
        for a, b in zip(cl0[:-1], cl0[1:]):
            ecart_s = (b["image"] - a["image"]) / fps
            if not (0.45 <= ecart_s <= 2.0):
                continue
            if a.get("type") != "rebond" or b.get("type") != "rebond":
                continue
            if _a_deja_frappe_entre(classes, a["image"], b["image"]):
                continue
            # Un pic de contact sol dans l'intervalle = second rebond (double
            # frappe) : insérer une frappe amortie ici masquerait le double
            # rebond et empêcherait de compter le point.
            if _a_contact_sol_entre(df_ball, a["image"], b["image"]):
                continue
            r = detecter_frappe_amortie_entre(
                df_ball, a["image"], b["image"], fps=fps,
                cote="lointain", y_split=y_split)
            if r is not None:
                r.setdefault("cache", None)
                r.setdefault("plage", None)
                ajouts.append(r)
        classes.extend(ajouts)
        classes.sort(key=lambda c: c["image"])

    if court is not None:
        for c in classes:
            c["terrain"] = verdict_terrain(court, c, simple, marge) if c["type"] == "rebond" else None
        filtrer_volee_projection_aberrante(classes)
    classes = corriger_cotes_par_trajectoire(classes, df_ball=df_ball, fps=fps, y_split=y_split)
    # Validation par les boîtes joueurs (f_joueur.py) : confirme/corrige les frappes et
    # rebonds, ajoute les frappes lointaines manquées. Placée avant la détection des
    # doubles rebonds pour qu'elle tienne compte des types/côtés corrigés.
    if df_joueurs is not None:
        classes, rapport_j = valider_par_joueurs(classes, df_ball, df_joueurs, fps=fps)
        if rapport_joueurs is not None:
            rapport_joueurs.extend(rapport_j)
    # La validation peut rétrograder une « frappe » en « rebond » : recalculer le
    # verdict terrain pour les événements devenus rebonds après coup.
    if court is not None:
        for c in classes:
            if c["type"] == "rebond" and c.get("terrain") is None:
                c["terrain"] = verdict_terrain(court, c, simple, marge)
    verifier_rebond_sans_frappe_sortie_champ(
        classes, fps, balle,
        largeur_px=largeur_px, hauteur_px=hauteur_px,
        marge_px=0.037 * hauteur_px,     # 40 px pour 1080, proportionnel ensuite
        court=court)
    detecter_frappe_balle_dehors(classes, balle, court, fps)
    doubles = detecter_doubles_rebonds(classes, fps, max_ecart_double_s)
    doubles += detecter_double_rebond_sol(classes, df_ball, fps, hauteur_px=hauteur_px)
    return classes, alertes_alternance(classes), doubles


def ignorer_apres_faute_service(classes, doubles, services, fps):
    """Les événements entre une faute de service et la mise en jeu du service suivant
    ne sont pas un échange : ils sont marqués 'ignore_apres_faute' et neutralisés."""
    srv = sorted(services, key=lambda s: s["frame_impact_approx"])
    zones = []
    for i, s in enumerate(srv):
        if not (s.get("faute") or s.get("let")):
            continue
        # le let rejoue le point : les rebonds de la balle du service-let ne
        # sont pas un échange non plus. Marge de 10 img : le 1er rebond peut
        # être classé légèrement avant l'impact.
        debut = s["frame_impact_approx"] - 10
        if i + 1 < len(srv) and _fini(srv[i + 1].get("frame_toss")):
            fin = srv[i + 1]["frame_toss"]
        else:
            fin = debut + 5 * fps          # pas de service suivant détecté : fenêtre de 5 s
        zones.append((debut, fin))

    for c in classes:
        if c.get("source") == "service" or c.get("numero_service"):
            continue                        # on garde l'événement du service lui-même
        if any(d < c["image"] < f for d, f in zones):
            c["ignore_apres_faute"] = True
            c["faute_point"] = False
            c["double_rebond"] = False
            c["motif_faute"] = None
            c["rebond_2_non_visible"] = False
            c["rebond_sans_frappe_sortie_champ"] = False

    doubles = [d for d in doubles
               if not any(a < d["rebond_1"] < b for a, b in zones)]
    return classes, doubles


def afficher_services(services, fps):
    """Tableau des services renvoyés par service_v2 (même si non rattachés à un événement)."""
    if not services:
        print("\nAucun service détecté (service_v2 a renvoyé une liste vide).")
        return
    print(f"\nSERVICES DÉTECTÉS ({len(services)}) :")
    print(f"{'n°':>3} {'toss':>7} {'impact':>7} {'t(s)':>6} {'côté':>8} {'serveur':>9} "
          f"{'zone':>8}  résultat")
    for i, s in enumerate(services, 1):
        f_imp = s.get("frame_impact_approx")
        f_toss = s.get("frame_toss")
        toss = f"{f_toss:7.0f}" if _fini(f_toss) else "      -"
        imp = f"{f_imp:7.0f}" if _fini(f_imp) else "      -"
        t_s = f"{f_imp / fps:6.2f}" if _fini(f_imp) else "     -"

        res = []
        if s.get("numero_service"):
            res.append(f"S{s['numero_service']}")
        if s.get("let"):
            res.append("LET")
        if s.get("faute"):
            res.append(f"FAUTE ({s.get('type_faute')})")
        if s.get("ace") is True:
            res.append("ACE")
        elif s.get("ace") is False:
            res.append("retour")
        if s.get("point_gagnant"):
            res.append(f"point : {s['point_gagnant']}")

        print(f"{i:3d} {toss} {imp} {t_s} {str(s.get('cote')):>8} "
              f"{str(s.get('serveur')):>9} {str(s.get('cote_xm')):>8}  "
              f"{' | '.join(res) if res else '-'}")
        if s.get("detail_faute"):
            print(f"{'':>8}-> {s['detail_faute']}")
        if s.get("ace_motif"):
            print(f"{'':>8}-> {s['ace_motif']}")


def main():
    print(">>> separation.py (version avec affichage des services) chargé")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--cache", type=int, default=10)
    ap.add_argument("--y-split", type=float, default=520.0)
    ap.add_argument("--court", default=None, help="court.json de CETTE vidéo")
    ap.add_argument("--players-csv", default=None, help="CSV joueurs (*_joueurs.csv), pour identifier le serveur")
    ap.add_argument("--sans-validation-joueurs", action="store_true",
                    help="désactive la validation des frappes/rebonds par les boîtes joueurs")
    ap.add_argument("--double", action="store_true", help="limites du double (défaut : simple)")
    ap.add_argument("--marge", type=float, default=MARGE_M)
    args = ap.parse_args()

    df_raw = pd.read_csv(args.csv)
    df_raw = filtrer_balles(df_raw, H_px2m=charger_homographie_court(args.court), v_max_px=140.0,
                            max_trou_interp=15)
    vis = df_raw[(df_raw["visible"] == 1) & df_raw["x"].notna() & df_raw["y"].notna()]
    if "source" in vis.columns:
        vis = vis[vis["source"].astype(str) != "interp"]
    balle = Balle(vis["frame"].astype(int).tolist(),
                  vis["x"].astype(float).tolist(),
                  vis["y"].astype(float).tolist(), fps=args.fps)
    # continuite_x=False et ecart_min=3 : on garde tous les événements, une frappe toute proche
    # d'un rebond ne doit pas le masquer
    evts = balle.detecter_rebonds(cache=args.cache, min_z=4, continuite_x=False, ecart_min=3)
    court = charger_court(args.court) if args.court else None
    larg, haut = resolution_auto(args.csv, args.court)
    print(f"Résolution utilisée : {larg:.0f}x{haut:.0f}")
    df_joueurs = pd.read_csv(args.players_csv) if args.players_csv else None
    rapport_joueurs = []
    classes, alertes, doubles = separer(evts, args.fps, args.y_split, court, not args.double,
                                        args.marge, balle=balle,
                                        largeur_px=larg, hauteur_px=haut,
                                        df_joueurs=None if args.sans_validation_joueurs else df_joueurs,
                                        rapport_joueurs=rapport_joueurs)
    if rapport_joueurs:
        print(f"\nVALIDATION PAR LES BOÎTES JOUEURS ({len(rapport_joueurs)}) :")
        for f, msg, detail in rapport_joueurs:
            print(f"  image {f:7.1f} : {msg} — {detail}")

    # Fusion avec la détection des services (même CSV balle, homologué via court.json)
    from fusion import analyser_avec_services
    court_srv = Court.load(args.court) if args.court else None
    classes, alertes, doubles, services = analyser_avec_services(
        classes, alertes, doubles, df_raw,
        fps=args.fps, hauteur_px=haut, df_joueurs=df_joueurs, court=court_srv)

    n = {t: sum(1 for c in classes if c["type"] == t) for t in ("rebond", "frappe", "incertain", "service")}
    print(f"{len(classes)} événements : {n['rebond']} rebonds, {n['frappe']} frappes, "
          f"{n['incertain']} incertains, {n['service']} services ajoutés (fps={args.fps:g})")
    print(f"Services renvoyés par service_v2 : {len(services)}\n")
    ent = f"{'image':>7} {'t(s)':>6} {'côté':>8} {'type':>9} {'rapport':>8}  fiabilité"
    if court:
        ent += f"{'':<26}{'X(m)':>6} {'Y(m)':>6}  terrain"
    print(ent)
    for c in classes:
        r = "   -   " if not _fini(c["rapport"]) else f"{c['rapport']:8.2f}"
        ligne = (f"{c['image']:7.1f} {c['image'] / args.fps:6.2f} {c['cote']:>8} {c['type']:>9} {r}  "
                 f"{c['fiabilite']:<28}")
        if court and c.get("terrain"):
            t = c["terrain"]
            ligne += f"{t['X']:6.2f} {t['Y']:6.2f}  {t['verdict']}"
        if c.get("faute_point"):
            ligne += f"  -> FAUTE ({c['motif_faute']})"
        if c.get("source") == "service" or c.get("numero_service"):
            tags = ["SERVICE"]
            if c.get("let"):
                tags.append("LET")
            if c.get("numero_service"):
                tags.append(f"S{c['numero_service']}")
            if c.get("faute_service"):
                tags.append("faute_service")
            if c.get("ace") is True:
                tags.append("ACE")
            elif c.get("ace") is False:
                tags.append("retour")
            ligne += f"  [{'+'.join(tags)}]"
        if c.get("rebond_sans_frappe_sortie_champ"):
            ligne += f"  -> {c.get('statut_rebond', 'rebond_sans_frappe_sortie_champ')}"
        if c.get("ignore_apres_faute"):
            ligne += "  [prep-service : ignoré]"
        print(ligne)
        if c["plage"]:
            print(f"{'':>8}-> rebond caché : instant estimé entre les images {c['plage'][0]:.1f} et {c['plage'][1]:.1f}")
    if doubles:
        print("\nDOUBLES REBONDS (faute au 2e rebond) :")
        for d in doubles:
            r2 = f"{d['rebond_2']:.0f}" if d.get("rebond_2") is not None else "hors champ"
            print(f"  - images {d['rebond_1']:.0f} et {r2} : côté {d['cote']}, "
                  f"écart {d['ecart_s']} s, terrain 2e rebond : {d.get('terrain_rebond_2')}")

    non_visibles = [c for c in classes if c.get("rebond_2_non_visible")]
    if non_visibles:
        print("\nDOUBLES REBONDS PROBABLES (2e rebond hors champ / non visible) :")
        for c in non_visibles:
            verdict = (c.get("terrain") or {}).get("verdict")
            print(
                f"  - image {c['image']:.0f} : côté {c['cote']}, terrain 1er rebond"
                f" : {verdict}"
            )

    afficher_services(services, args.fps)

    afficher_score(classes, fps=args.fps)



if __name__ == "__main__":
    main()