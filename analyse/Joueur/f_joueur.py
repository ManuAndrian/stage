"""validation_joueurs.py — valide les frappes et rebonds avec la BOÎTE DES JOUEURS.

Principe (toutes les mesures en hauteurs de joueur H = y2 - y1, donc sans pixels fixes) :
  - une FRAPPE : la balle fait demi-tour (extremum de y) dans la zone raquette du joueur, c'est-à-dire
    à moins de ZONE_DX_MAX H de sa boîte, à hauteur de raquette (fraction de hauteur ZONE_FRAC_MIN..MAX) ;
  - un REBOND AU SOL à côté d'un joueur : même zone horizontale mais à hauteur des pieds
    (fraction >= PIED_FRAC_MIN) ;
  - un coup lointain que ni B ni A ne peuvent avoir joué (balle loin de toute boîte alors que les
    boîtes sont suivies) est rétrogradé en « incertain ».
Rien n'est supprimé : chaque changement est noté dans l'événement (`validation_joueur`, `cote_avant`...)
et dans le rapport renvoyé. Si aucun joueur n'est suivi près de l'événement : « non vérifiable », inchangé.

Fraction de hauteur : (y_balle - y1) / H ; 0 = haut de la boîte, 1 = pieds.
Mesures sur match1 (joueur lointain) : 9 frappes de B -> fraction 0.41 à 0.74 ; 2 rebonds à ses pieds -> 0.86 et 0.89.
La marge entre 0.74 et 0.86 est de 0.12 : à revalider sur d'autres vidéos.
"""
import numpy as np
import pandas as pd

ZONE_DX_MAX = 0.60      # écart horizontal balle / boîte, en H
ZONE_FRAC_MIN = -0.30   # un peu au-dessus de la boîte (raquette levée)
ZONE_FRAC_MAX = 0.80    # en dessous : balle proche du sol
PIED_FRAC_MIN = 0.85
PIED_FRAC_MAX = 1.40
ECART_RETOURNEMENT = 0.15   # la balle doit repartir d'au moins 0.15 H de chaque côté de l'extremum
FENETRE_EXT = 8             # extremum de y sur +-8 images
TOL_EVT = 6                 # images : un événement et un demi-tour sont « le même » à moins de 6 images
TOL_BOITE = 3               # images : boîte la plus proche (le CSV joueurs est échantillonné)
LOIN_MAX_H = 1.5            # balle à plus de 1.5 H de toute boîte suivie = hors de portée
Y_M_LOINTAIN_MAX = 10.5     # un joueur « lointain » est du côté lointain du filet (11.885 m)
Y_M_PROCHE_MIN = 13.0
LARGEUR_DOUBLE = 10.97


def _joueurs(df_joueurs):
    out = {}
    if df_joueurs is None or len(df_joueurs) == 0:
        return out
    for nom, g in df_joueurs.groupby("joueur"):
        g = g.drop_duplicates("frame_csv").sort_values("frame_csv").set_index("frame_csv")
        g = g.assign(H=g["y2"] - g["y1"])
        out[nom] = g[g["H"] > 20]
    return out


def _boite(g, f, tol=TOL_BOITE):
    """Ligne de g la plus proche de l'image f (à tol images près), ou None."""
    idx = g.index.to_numpy()
    if len(idx) == 0:
        return None
    k = int(np.abs(idx - f).argmin())
    return g.iloc[k] if abs(int(idx[k]) - f) <= tol else None


def _hors_jeu(r):
    """Personne suivie qui n'est pas en jeu : hors des lignes de côté (> 0.4 m) ET près du filet (8-16 m).
    Typiquement le ramasseur ou l'arbitre au poteau (match1 « B » avant l'image 250 : x_m ≈ 12, y_m ≈ 13)."""
    x_m, y_m = float(r["x_m"]), float(r["y_m"])
    return (x_m > LARGEUR_DOUBLE + 0.4 or x_m < -0.4) and 8.0 <= y_m <= 16.0


def _cote_de(r):
    if _hors_jeu(r):
        return None
    y_m = float(r["y_m"])
    if y_m < Y_M_LOINTAIN_MAX:
        return "lointain"
    if y_m > Y_M_PROCHE_MIN:
        return "proche"
    return None                        # près du filet : ni l'un ni l'autre, on n'en tire rien


def position_relative(x, y, r):
    """(écart horizontal à la boîte en H, fraction de hauteur) de la balle par rapport à la boîte r."""
    H = float(r["H"])
    dx = max(float(r["x1"]) - x, 0.0, x - float(r["x2"])) / H
    return dx, (y - float(r["y1"])) / H


def distance_boite(x, y, r):
    """Distance (en H) entre la balle et le rectangle de la boîte : 0 si elle est dedans."""
    H = float(r["H"])
    dx = max(float(r["x1"]) - x, 0.0, x - float(r["x2"]))
    dy = max(float(r["y1"]) - y, 0.0, y - float(r["y2"]))
    return float(np.hypot(dx, dy)) / H


def en_zone_raquette(dx, frac):
    return dx <= ZONE_DX_MAX and ZONE_FRAC_MIN <= frac <= ZONE_FRAC_MAX


def au_pied(dx, frac):
    return dx <= ZONE_DX_MAX and PIED_FRAC_MIN <= frac <= PIED_FRAC_MAX


def _retournements_en_zone(vis, joueurs, cotes):
    """Demi-tours de la balle dans la zone raquette d'un joueur : [(image, nom, cote, dx, frac, x, y)].
    Côté lointain la balle monte vers lui puis redescend : minimum de y. Côté proche : maximum de y."""
    fr, xs, ys = vis["frame"].to_numpy(), vis["x"].to_numpy(float), vis["y"].to_numpy(float)
    trouves = []
    for nom, g in joueurs.items():
        for k in range(len(vis)):
            r = _boite(g, int(fr[k]))
            if r is None:
                continue
            cote = _cote_de(r)
            if cote is None or cote not in cotes:
                continue
            dx, frac = position_relative(xs[k], ys[k], r)
            if not en_zone_raquette(dx, frac):
                continue
            fen = (fr >= fr[k] - FENETRE_EXT) & (fr <= fr[k] + FENETRE_EXT)
            if fen.sum() < 4:
                continue
            H = float(r["H"])
            av = (fr >= fr[k] - FENETRE_EXT) & (fr < fr[k])
            ap = (fr > fr[k]) & (fr <= fr[k] + FENETRE_EXT)
            if not av.any() or not ap.any():
                continue
            if cote == "lointain":
                est_ext = ys[k] <= ys[fen].min()
                ecart = min(ys[av].max() - ys[k], ys[ap].max() - ys[k])
            else:
                est_ext = ys[k] >= ys[fen].max()
                ecart = min(ys[k] - ys[av].min(), ys[k] - ys[ap].min())
            if est_ext and ecart >= ECART_RETOURNEMENT * H:
                trouves.append((int(fr[k]), nom, cote, dx, frac, float(xs[k]), float(ys[k])))
    trouves.sort()
    fusion = []                          # un demi-tour par joueur à moins de FENETRE_EXT images : le plus proche de la boîte
    for t in trouves:
        if fusion and fusion[-1][1] == t[1] and t[0] - fusion[-1][0] <= FENETRE_EXT:
            if t[3] < fusion[-1][3]:
                fusion[-1] = t
        else:
            fusion.append(t)
    return fusion


def _position_balle(vis, f):
    fr = vis["frame"].to_numpy()
    k = int(np.abs(fr - f).argmin())
    if abs(int(fr[k]) - f) > 3:
        return None
    return float(vis["x"].iloc[k]), float(vis["y"].iloc[k])


def valider_par_joueurs(classes, df_balle, df_joueurs, fps=30.0, cotes=("lointain",), ajouter=True):
    """Valide / corrige les événements avec la boîte des joueurs. Retourne (classes, rapport).

    cotes   : côtés dont on AJOUTE les frappes manquantes (défaut : lointain, là où la détection par la
              balle seule est faible). La validation, la rétrogradation et la correction de côté
              s'appliquent aux deux côtés.
    ajouter : False = ne pas ajouter d'événements, seulement annoter les existants.
    """
    rapport = []
    joueurs = _joueurs(df_joueurs)
    if not joueurs or df_balle is None or len(df_balle) == 0:
        return classes, rapport
    vis = df_balle[df_balle["visible"] == 1]
    if "source" in vis.columns:
        vis = vis[vis["source"] != "interp"]
    vis = vis.sort_values("frame").reset_index(drop=True)
    if len(vis) < 8:
        return classes, rapport

    demi_tours = _retournements_en_zone(vis, joueurs, cotes=("lointain", "proche"))

    def tour_proche(f, cote=None):
        c = [t for t in demi_tours if abs(t[0] - f) <= TOL_EVT and (cote is None or t[2] == cote)]
        return min(c, key=lambda t: abs(t[0] - f)) if c else None

    def boites_suivies(f):
        out = []
        for nom, g in joueurs.items():
            r = _boite(g, int(round(f)), tol=2 * TOL_EVT)
            if r is not None and _cote_de(r) is not None:
                out.append((nom, r))
        return out

    for c in classes:
        f = float(c["image"])
        t = c.get("type")
        if t not in ("frappe", "frappe_en_air", "incertain", "rebond"):
            continue
        # événements issus du service : traités par le détecteur de services, on n'y touche pas
        if c.get("source") == "service":
            continue
        pos = _position_balle(vis, int(round(f)))
        if pos is None:
            c["validation_joueur"] = "non_verifiable (balle absente)"
            continue
        x, y = pos
        suivies = boites_suivies(f)

        # --- FRAPPES -------------------------------------------------------------------------
        if t in ("frappe", "frappe_en_air", "incertain"):
            en_zone = []
            for nom, r in suivies:
                dx, frac = position_relative(x, y, r)
                if en_zone_raquette(dx, frac):
                    en_zone.append((dx, nom, _cote_de(r), frac))
            tour = None
            if en_zone:
                dx, nom, cj, frac = min(en_zone)
                tt = tour_proche(f)
                tour = tt if (tt is not None and tt[1] == nom) else None
            if en_zone and tour is not None:
                # zone raquette + demi-tour de la balle : frappe confirmée par la boîte
                c["joueur"] = nom
                c["validation_joueur"] = f"frappe_validee ({nom}, dx={dx:.2f} H, hauteur={frac:+.2f} H, demi-tour)"
                if c.get("cote") != cj and cj is not None:
                    rapport.append((f, f"côté {c.get('cote')} -> {cj}", c["validation_joueur"]))
                    c["cote_avant"] = c.get("cote")
                    c["cote"] = cj
                    c["raison"] = (c.get("raison") or "") + f" | côté corrigé par la boîte de {nom}"
                elif t == "incertain" and cj == "lointain":
                    c["type"] = "frappe"            # promotion « incertain -> frappe » : côté lointain seulement
                    c["fiabilite"] = "validé par la boîte joueur"
                    c["raison"] = f"balle dans la zone raquette de {nom} avec demi-tour"
                    rapport.append((f, "incertain -> frappe lointain", c["validation_joueur"]))
                else:
                    rapport.append((f, "frappe confirmée", c["validation_joueur"]))
            elif en_zone:
                # la balle est près du joueur mais ne fait pas demi-tour : manipulation, passage, ou toss
                dx, nom, cj, frac = min(en_zone)
                heuristique = "inversion/frappe" in (c.get("fiabilite") or "") \
                    or "frappe lointain" in (c.get("fiabilite") or "")
                if heuristique and t == "frappe" and cj == c.get("cote"):
                    # frappe promue par la trajectoire seule, à côté du joueur de son côté,
                    # sans demi-tour : c'est un rebond (ex. ml1 f612, balle aux pieds de B)
                    c["validation_joueur"] = f"dans la zone de {nom} sans demi-tour -> rebond (dx={dx:.2f} H, hauteur={frac:+.2f} H)"
                    c["type_avant_validation"] = "frappe"
                    c["type"] = "rebond"
                    c["fiabilite"] = "corrigé par la boîte joueur"
                    c["raison"] = c["validation_joueur"]
                    rapport.append((f, "frappe -> rebond (pas de demi-tour)", c["validation_joueur"]))
                else:
                    c["validation_joueur"] = f"dans la zone de {nom} sans demi-tour (dx={dx:.2f} H, hauteur={frac:+.2f} H)"
                if (c.get("cote") == "lointain" and cj == "proche") \
                        or c.get("secours_amortie"):
                    c["type_avant_validation"] = t
                    c["type"] = "incertain"
                    c["fiabilite"] = "frappe non validée : zone joueur sans demi-tour (secours)" \
                        if c.get("secours_amortie") else \
                        "frappe lointaine non validée : balle près du joueur proche, sans demi-tour"
                    c["raison"] = c["validation_joueur"]
                    rapport.append((f, "frappe -> incertain", c["validation_joueur"]))
            elif not suivies:
                c["validation_joueur"] = "non_verifiable (aucun joueur suivi)"
                if c.get("secours_amortie"):
                    c["type_avant_validation"] = t
                    c["type"] = "incertain"
                    c["fiabilite"] = "frappe de secours non validée : aucun joueur suivi"
                    rapport.append((f, "frappe de secours -> incertain", c["validation_joueur"]))
            else:
                d_min = min(distance_boite(x, y, r) for _, r in suivies)
                if (c.get("cote") == "lointain" and d_min > LOIN_MAX_H) \
                        or c.get("secours_amortie"):
                    c["validation_joueur"] = f"frappe_non_validee (balle à {d_min:.2f} H de toute boîte)"
                    c["type_avant_validation"] = t
                    c["type"] = "incertain"
                    c["fiabilite"] = "frappe de secours non validée par la boîte joueur" \
                        if c.get("secours_amortie") else \
                        "frappe lointaine non validée par la boîte joueur"
                    c["raison"] = c["validation_joueur"]
                    rapport.append((f, "frappe -> incertain", c["validation_joueur"]))
                else:
                    c["validation_joueur"] = f"hors zone raquette ({d_min:.2f} H de la boîte la plus proche)"
            continue

        # --- REBONDS -------------------------------------------------------------------------
        if c.get("cote") != "lointain":
            continue
        if not suivies:
            c["validation_joueur"] = "non_verifiable (aucun joueur suivi)"
            continue
        pos_rel = [(nom, *position_relative(x, y, r), _cote_de(r)) for nom, r in suivies]
        pied = [p for p in pos_rel if au_pied(p[1], p[2])]
        zone = [p for p in pos_rel if en_zone_raquette(p[1], p[2])]
        if zone and tour_proche(f) is not None and tour_proche(f)[1] == zone[0][0]:
            nom = zone[0][0]
            c["validation_joueur"] = f"rebond_suspect (demi-tour à hauteur de raquette de {nom})"
            c["type_avant_validation"] = "rebond"
            c["type"] = "frappe"
            c["joueur"] = nom
            c["fiabilite"] = "validé par la boîte joueur"
            c["raison"] = c["validation_joueur"]
            rapport.append((f, "rebond lointain -> frappe", c["validation_joueur"]))
        elif pied:
            c["validation_joueur"] = f"rebond_confirme (au sol, pieds de {pied[0][0]})"
            rapport.append((f, "rebond confirmé (pieds)", c["validation_joueur"]))
        else:
            d_min = min(distance_boite(x, y, r) for _, r in suivies)
            c["validation_joueur"] = f"rebond_coherent (loin des raquettes, {d_min:.2f} H)"

    # --- FRAPPES MANQUÉES : demi-tour à hauteur de raquette sans événement de frappe proche -----
    if ajouter:
        existants = [float(e["image"]) for e in classes if e.get("type") in ("frappe", "frappe_en_air")]
        for f, nom, cj, dx, frac, x, y in demi_tours:
            if cj not in cotes:
                continue
            if any(abs(f - e) <= TOL_EVT for e in existants):
                continue
            ev = {"image": float(f), "t": f / fps, "cote": cj, "type": "frappe", "rapport": float("nan"),
                  "fiabilite": "détecté par la boîte joueur",
                  "raison": f"demi-tour de la balle à hauteur de raquette de {nom} (dx={dx:.2f} H, {frac:+.2f} H)",
                  "x": x, "y": y, "cache": False, "plage": None, "terrain": None, "evt": None,
                  "joueur": nom, "validation_joueur": "frappe_ajoutee_par_la_boite"}
            classes.append(ev)
            rapport.append((float(f), f"frappe {cj} ajoutée", ev["raison"]))

    classes.sort(key=lambda e: float(e["image"]))
    return classes, rapport