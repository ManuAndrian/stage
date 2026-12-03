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
from pathlib import Path

import numpy as np

from balle import Balle
from match import calculer_score_sur_liste

R_BAS = 1.0          # en dessous : rebond
R_HAUT = 1.8         # au-dessus : frappe
V_MIN = 30.0         # px/s : en dessous, la vitesse "avant" est trop faible pour un rapport
MARGE_M = 0.25       # mètres : zone "limite" autour des lignes

LARGEUR_DOUBLE = 10.97
LARGEUR_SIMPLE = 8.23
LONGUEUR = 23.77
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

# bornes plausibles de la projection au sol (mètres) : au-delà, c'est une volée mal projetée
Y_MIN_PLAUSIBLE_M = -12.0
Y_MAX_PLAUSIBLE_M = LONGUEUR + 4.0       # 27.77 m : garde les vraies sorties (~25 m), filtre l'extrême
X_MIN_PLAUSIBLE_M = -3.0
X_MAX_PLAUSIBLE_M = 16.0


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
                             min_ecart_s=MIN_ECART_DOUBLE_REBOND_S):
    """Détecte les doubles rebonds (deux rebonds consécutifs du même côté dans un délai court).
    Dans tous les cas (deuxième rebond dedans, limite ou dehors), le deuxième rebond est une faute.
    Retourne une liste de résumés et enrichit chaque événement concerné.
    """
    cl = sorted(classes, key=lambda c: c["image"])
    for c in cl:
        c.setdefault("double_rebond", False)
        c.setdefault("faute_point", False)
        c.setdefault("motif_faute", None)

    doubles = []
    for i, (a, b) in enumerate(zip(cl[:-1], cl[1:])):
        if a["type"] == "rebond" and b["type"] == "rebond" and a["cote"] == b["cote"]:
            dt_s = (b["image"] - a["image"]) / fps
            # Vérifie qu'aucune frappe ne s'est glissée entre a et b
            frappe_entre = any(
                ev.get("type") in ("frappe", "frappe_en_air")
                and a["image"] < ev["image"] < b["image"]
                for ev in cl
            )
            if min_ecart_s <= dt_s <= max_ecart_s and not frappe_entre:
                if a.get("cache") or b.get("cache"):
                    # rebond estimé dans un trou : signalé, mais pas de faute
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


def verifier_rebond_sans_frappe_sortie_champ(
    classes,
    fps,
    balle=None,
    largeur_px=LARGEUR_IMAGE_PX,
    hauteur_px=HAUTEUR_IMAGE_PX,
    marge_px=MARGE_BORD_IMAGE_PX,
    max_fin_s=2.5,
    max_delai_reprise_s=1.8,
):
    """Marque et signale comme faute probable (2e rebond non visible / hors champ)
    un rebond valide ('dedans' / 'limite') sans frappe suivante lorsque la balle
    sort près d'un bord, s'arrête en fin de séquence, ou repart depuis le côté
    proche vers le côté lointain sans frappe proche intermédiaire."""
    cl = sorted(classes, key=lambda c: c["image"])
    for c in cl:
        c.setdefault("rebond_sans_frappe_sortie_champ", False)
        c.setdefault("rebond_2_non_visible", False)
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

        # Uniquement depuis le côté 'proche' : si un rebond proche est suivi d'un
        # événement côté 'lointain' sans frappe proche détectée entre les deux
        reprise_autre_cote_sans_frappe = False
        if (
            c.get("cote") == "proche"
            and suivant is not None
            and suivant.get("cote") == "lointain"
        ):
            dt_s = (suivant["image"] - c["image"]) / fps
            if 0.35 <= dt_s <= max_delai_reprise_s:
                reprise_autre_cote_sans_frappe = True

        if (sortie_bord and (fin_proche_clip or suivant is None)) or reprise_autre_cote_sans_frappe:
            c["rebond_sans_frappe_sortie_champ"] = True
            c["rebond_2_non_visible"] = True
            c["double_rebond"] = True
            c["faute_point"] = True
            c["motif_faute"] = "double rebond (2e hors champ / non visible)"
            c["statut_rebond"] = "rebond_valide_sans_frappe_sortie_champ"

    return cl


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
def separer(evenements, fps, y_split=520.0, court=None, simple=True, marge=MARGE_M,
            max_ecart_double_s=MAX_ECART_DOUBLE_REBOND_S, balle=None,
            largeur_px=LARGEUR_IMAGE_PX, hauteur_px=HAUTEUR_IMAGE_PX):
    """evenements : sortie de Balle.detecter_rebonds. Retourne (liste classée, alertes, doubles)."""
    classes = [classer(e, fps, y_split) for e in sorted(evenements, key=lambda e: e["frame"])]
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
    if court is not None:
        for c in classes:
            c["terrain"] = verdict_terrain(court, c, simple, marge) if c["type"] == "rebond" else None
        filtrer_volee_projection_aberrante(classes)
    verifier_rebond_sans_frappe_sortie_champ(
        classes, fps, balle,
        largeur_px=largeur_px, hauteur_px=hauteur_px,
        marge_px=0.037 * hauteur_px)     # 40 px pour 1080, proportionnel ensuite
    doubles = detecter_doubles_rebonds(classes, fps, max_ecart_double_s)
    return classes, alertes_alternance(classes), doubles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--cache", type=int, default=10)
    ap.add_argument("--y-split", type=float, default=520.0)
    ap.add_argument("--court", default=None, help="court.json de CETTE vidéo")
    ap.add_argument("--double", action="store_true", help="limites du double (défaut : simple)")
    ap.add_argument("--marge", type=float, default=MARGE_M)
    args = ap.parse_args()

    balle = Balle.from_csv(args.csv, fps=args.fps)
    # continuite_x=False et ecart_min=3 : on garde tous les événements, une frappe toute proche
    # d'un rebond ne doit pas le masquer
    evts = balle.detecter_rebonds(cache=args.cache, min_z=4, continuite_x=False, ecart_min=3)
    court = charger_court(args.court) if args.court else None
    larg, haut = resolution_auto(args.csv, args.court)
    print(f"Résolution utilisée : {larg:.0f}x{haut:.0f}")
    classes, alertes, doubles = separer(evts, args.fps, args.y_split, court, not args.double,
                                        args.marge, balle=balle,
                                        largeur_px=larg, hauteur_px=haut)

    n = {t: sum(1 for c in classes if c["type"] == t) for t in ("rebond", "frappe", "incertain")}
    print(f"{len(classes)} événements : {n['rebond']} rebonds, {n['frappe']} frappes, "
          f"{n['incertain']} incertains (fps={args.fps:g})\n")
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
        if c.get("rebond_sans_frappe_sortie_champ"):
            ligne += f"  -> {c.get('statut_rebond', 'rebond_sans_frappe_sortie_champ')}"
        print(ligne)
        if c["plage"]:
            print(f"{'':>8}-> rebond caché : instant estimé entre les images {c['plage'][0]:.1f} et {c['plage'][1]:.1f}")
    print("\nALERTES :" if alertes else "\nAucune alerte d'alternance.")
    for a in alertes:
        print("  -", a)

    if doubles:
        print("\nDOUBLES REBONDS (faute au 2e rebond) :")
        for d in doubles:
            print(f"  - images {d['rebond_1']:.0f} et {d['rebond_2']:.0f} : côté {d['cote']}, "
                  f"écart {d['ecart_s']} s, terrain 2e rebond : {d['terrain_rebond_2']}")

    non_visibles = [c for c in classes if c.get("rebond_2_non_visible")]
    if non_visibles:
        print("\nDOUBLES REBONDS PROBABLES (2e rebond hors champ / non visible) :")
        for c in non_visibles:
            print(
                f"  - image {c['image']:.0f} : côté {c['cote']}, terrain 1er rebond"
                f" : {c['terrain']['verdict']}"
            )

    calculer_score_sur_liste(classes)




if __name__ == "__main__":
    main()