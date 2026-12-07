# match.py — évaluation des points et score à partir des événements classés par separation.py
#
# Usage :
#   from match import calculer_score_sur_liste
#   classes, alertes, doubles = separer(...)
#   pts = calculer_score_sur_liste(classes)

POINTS_TENNIS = [0, 15, 30, 40]


def attribuer_point(classes):
    """Désigne le gagnant du point d'après le dernier événement. Ne corrige rien."""
    cl = sorted(classes, key=lambda c: c["image"])
    if not cl:
        return {"gagnant": None, "raison": "aucun événement"}
    d = cl[-1]
    oppose = {"proche": "lointain", "lointain": "proche"}
    if d["type"] in ("frappe", "frappe_en_air"):
        return {"gagnant": None, "raison": "dernier événement = frappe : issue inconnue",
                "image": d["image"]}
    verdict = (d.get("terrain") or {}).get("verdict")
    if d["type"] == "rebond" and verdict == "dedans":
        return {"gagnant": oppose[d["cote"]], "image": d["image"],
                "raison": "rebond dedans sans retour (gagnant, ace ou double rebond)"}
    if d["type"] == "rebond" and verdict == "dehors":
        return {"gagnant": d["cote"], "image": d["image"],
                "raison": "rebond dehors : faute du frappeur"}
    return {"gagnant": None, "image": d["image"],
            "raison": f"verdict {verdict} : à vérifier"}

POINTS_TENNIS = [0, 15, 30, 40]

def calculer_score_sur_liste(liste_evenements, pts_bruts=None, fps=30.0,
                             ecart_min_points_s=1.5):
    """1 point par double rebond (faute_point) ou par balle dehors, dans les deux sens.
       Ne recalcule rien : lit ce que separation.py a décidé.
       ecart_min_points_s : deux points réels ne peuvent pas se suivre plus vite
       (évite de compter les 'rebonds' de fin de jeu / arrêt de jeu)."""
    pts = {"proche": 0, "lointain": 0} if pts_bruts is None else dict(pts_bruts)
    adv = {"proche": "lointain", "lointain": "proche"}
    hist = []
    derniere_image = None
    for ev in sorted(liste_evenements, key=lambda e: e["image"]):
        if ev.get("type") != "rebond":
            continue
        cote = ev["cote"]
        verdict = (ev.get("terrain") or {}).get("verdict")
        if ev.get("faute_point"):                 # double rebond visible ou 2e hors champ
            gagnant, raison = adv[cote], ev.get("motif_faute") or "double rebond"
        elif verdict == "dehors":                  # balle dehors : le frappeur fait faute
            gagnant, raison = cote, "balle dehors"
        else:
            continue
        if derniere_image is not None and (ev["image"] - derniere_image) / fps < ecart_min_points_s:
            continue                               # même point / arrêt de jeu : pas un nouveau point
        derniere_image = ev["image"]
        pts[gagnant] += 1
        hist.append(f"image {ev['image']:.0f} : +1 {gagnant} ({raison}, rebond côté {cote})")

    print("=== POINTS ===")
    for h in hist:
        print(" -", h)
    if not hist:
        print(" - aucun cas")
    aff = lambda n: POINTS_TENNIS[n] if n < 4 else f"{n} pts"
    print(f"Proche {aff(pts['proche'])} - {aff(pts['lointain'])} Lointain")
    return pts