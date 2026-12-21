"""
Balle : détection des rebonds à partir du CSV produit par WASB (run_video.py).

PRINCIPE
  Dans l'image, y augmente vers le bas. Quand la balle descend, sa hauteur ajoute
  une vitesse VERS LE BAS (+) ; après le rebond elle monte, donc une vitesse VERS LE
  HAUT (-). Au rebond, la vitesse verticale dans l'image (vy, en px/image) fait donc
  un SAUT NÉGATIF brutal, que la balle vienne vers la caméra ou s'en éloigne :
      vers la caméra : vy passe par ex. de +23 à +7
      s'éloigne      : vy passe par ex. de  -2 à -12
  (valeurs obtenues par simulation, caméra haute derrière le fond du court)

  Méthode : pour chaque détection, on ajuste une droite y(t) sur les images AVANT
  et une autre sur les images APRÈS. saut = pente_avant - pente_après. Un rebond =
  un saut positif élevé, maximum local. Les deux droites se croisent au point de
  contact avec le sol, ce qui donne l'instant (fraction d'image) et la position.

  y_max : si la vitesse verticale CHANGE DE SIGNE (la balle descendait, elle monte),
  le rebond est aussi un maximum local de y dans l'image (la règle classique).
  Ça n'arrive pas toujours : quand la balle va vers la caméra ou s'en éloigne, la
  vitesse peut seulement chuter sans changer de signe. Le champ "y_max" l'indique,
  mais le critère de détection reste le saut de vitesse, pas le maximum de y.

  Une frappe de raquette produit aussi un saut de vitesse : ce script NE sait PAS
  la distinguer d'un rebond (voir la remarque dans le message d'accompagnement).

CSV ATTENDU : colonnes frame, x, y, visible (et éventuellement source).
Les points interpolés (source == "interp") sont IGNORÉS par défaut : une
interpolation linéaire gomme justement la cassure qu'on cherche.

UTILISATION
    balle = Balle.from_csv("video7_ball.csv", fps=30)
    rebonds = balle.detecter_rebonds()
    court = Court(coins_px, "doubles", (w, h))             # classe de court.py
    for r in rebonds:
        if r["type"] == "rebond":
            X, Y = court.pixel_to_court([r["x"], r["y"]])[0]   # valable : la balle est au sol
            dedans = court.est_dedans([r["x"], r["y"]])

Les seuils (min_saut) sont en px/image : ils dépendent de la résolution, de la
cadence et de la distance à la caméra. À régler sur vos propres annotations.
"""
import csv

import numpy as np


def _droite(t, v, sigma_min):
    """Ajuste v = a + b*t. Retourne (b, a, erreur-type de b).
    sigma_min : plancher du bruit de détection (px), évite une erreur nulle
    quand 3 points sont presque alignés par hasard."""
    tm = t.mean()
    sxx = ((t - tm) ** 2).sum()
    b = ((t - tm) * (v - v.mean())).sum() / sxx
    a = v.mean() - b * tm
    res = v - (a + b * t)
    sigma = max(float(np.sqrt((res ** 2).sum() / max(len(t) - 2, 1))), sigma_min)
    return float(b), float(a), sigma / float(np.sqrt(sxx))


def _jusqu_au_changement(t, y, seuil=10.0):
    """Nombre de premiers points à garder avant un retournement BRUTAL de la direction
    verticale (typiquement une frappe juste après un trou). Au moins 2 points si possible."""
    if len(t) < 3:
        return len(t)
    v0 = (y[1] - y[0]) / (t[1] - t[0])
    for k in range(2, len(t)):
        v = (y[k] - y[k - 1]) / (t[k] - t[k - 1])
        if v * v0 < 0 and abs(v - v0) > seuil:
            return k
    return len(t)


class Balle:
    def __init__(self, frames, x, y, fps=30.0):
        frames = np.asarray(frames, dtype=int)
        ordre = np.argsort(frames, kind="stable")
        self.frames = frames[ordre]
        self.x = np.asarray(x, dtype=float)[ordre]
        self.y = np.asarray(y, dtype=float)[ordre]
        self.fps = float(fps)

    @classmethod
    def from_csv(cls, chemin, fps=30.0, avec_interp=False):
        F, X, Y = [], [], []
        with open(chemin, newline="") as fh:
            for r in csv.DictReader(fh):
                if str(r.get("visible", "1")).strip() not in ("1", "1.0"):
                    continue
                if r.get("x", "") == "" or r.get("y", "") == "":
                    continue
                if not avec_interp and r.get("source", "raw") == "interp":
                    continue
                F.append(int(float(r["frame"])))
                X.append(float(r["x"]))
                Y.append(float(r["y"]))
        return cls(F, X, Y, fps)

    def segments(self, max_trou=4):
        """Indices des détections regroupées en trajectoires continues
        (on coupe quand plus de max_trou images manquent d'affilée)."""
        if len(self.frames) == 0:
            return []
        coupures = np.where(np.diff(self.frames) - 1 > max_trou)[0] + 1
        return np.split(np.arange(len(self.frames)), coupures)

    def detecter_rebonds(self, fenetre=4, min_pts=3, min_saut=2.0, ecart_min=6, max_trou=4,
                         max_vitesse=60.0, min_z=4.0, sigma_min=0.5, continuite_x=False, cache=0,
                         min_saut_frappe=8.0,
                         fenetre_cache=10, pts_cache=6, vitesse_min_cache=6.0,
                         trou_min_cache=2):
        """
        fenetre   : nombre d'images prises avant / après chaque point pour ajuster les droites
        min_pts   : points minimum de chaque côté (pivot compris)
        min_saut  : saut de vitesse verticale minimal, en px/image (à calibrer)
        ecart_min : deux rebonds ne peuvent pas être plus proches que ça (en images)
        max_trou  : images manquantes tolérées à l'intérieur d'une trajectoire
        min_z     : le saut doit dépasser min_z fois son incertitude statistique
                      (mesurée sur les points eux-mêmes). Écarte les sauts dus au bruit,
                      sans dépendre de la résolution. 4 = exigeant, 2 = permissif.
        sigma_min : plancher du bruit de détection en pixels
        cache     : si > 0, cherche aussi les rebonds CACHÉS (balle masquée par un joueur,
                      une raquette...) : quand deux trajectoires sont séparées par un trou
                      de plus de max_trou et d'au plus `cache` images, on prolonge chaque
                      trajectoire par une droite ; si les deux droites se croisent DANS le
                      trou avec un saut de vitesse significatif, on estime un rebond caché
                      (champ "cache" = True). Estimation moins précise, à vérifier à l'œil.
        fenetre_cache / pts_cache : pour un rebond caché, les droites sont ajustées sur les
                      pts_cache derniers/premiers points situés à moins de fenetre_cache
                      images du trou (plus large que `fenetre`, car il y a souvent peu de
                      points juste avant un trou)
        trou_min_cache : plus petit trou (en images manquantes) cherché pour un rebond caché
        vitesse_min_cache : méthode par le déplacement : vitesse verticale minimale (px/image,
                      balle qui descend) avant le trou pour estimer un rebond caché
        continuite_x : si True, exige que le mouvement LATÉRAL (x dans l'image) continue
                      au rebond : même sens et vitesse entre 0,4x et 1,6x (la terre battue
                      freine un peu, la perspective accélère vers la caméra). Une frappe
                      change souvent la direction latérale. Simulation : ~89 % des rebonds
                      passent, ~17 % des frappes.
        max_vitesse : vitesse verticale max plausible (px/image) ; au-delà, c'est un
                      artefact (fausse détection raccordée à une trajectoire), on ignore
        Retourne une liste de dict triée par instant :
          frame (float, fraction d'image), frame_proche (int), x, y (pixels, au point de
          contact), saut, z, vy_avant, vy_apres, y_max (bool), type
        """
        cands = []
        segs = self.segments(max_trou)
        for seg in segs:
            if len(seg) < 2 * min_pts - 1:
                continue
            t = self.frames[seg].astype(float)
            x, y = self.x[seg], self.y[seg]
            for i in range(len(seg)):
                av = (t >= t[i] - fenetre) & (t <= t[i])
                ap = (t >= t[i]) & (t <= t[i] + fenetre)
                if av.sum() < min_pts or ap.sum() < min_pts:
                    continue
                b1, a1, se1 = _droite(t[av], y[av], sigma_min)
                b2, a2, se2 = _droite(t[ap], y[ap], sigma_min)
                if abs(b1) > max_vitesse or abs(b2) > max_vitesse:
                    continue
                saut = b1 - b2
                z = saut / float(np.hypot(se1, se2))
                # point de contact = croisement des deux droites (si proche du pivot)
                ts = t[i]
                if abs(b1 - b2) > 1e-6:
                    tc = (a2 - a1) / (b1 - b2)
                    if abs(tc - t[i]) <= 1.5:
                        ts = tc
                ys = 0.5 * ((b1 * ts + a1) + (b2 * ts + a2))
                bx1, ax1 = np.polyfit(t[av], x[av], 1)
                bx2, ax2 = np.polyfit(t[ap], x[ap], 1)
                xs = 0.5 * ((bx1 * ts + ax1) + (bx2 * ts + ax2))
                y_max = (b1 > 0) and (b2 < 0)
                cands.append({"frame": float(ts), "frame_proche": int(t[i]),
                              "x": float(xs), "y": float(ys), "saut": float(saut), "z": float(z),
                              "vy_avant": float(b1), "vy_apres": float(b2),
                              "vx_avant": float(bx1), "vx_apres": float(bx2),
                              "y_max": bool(y_max), "cache": False, "plage": None, "type": "rebond"})

        # rebonds cachés (balle masquée par un joueur, une raquette...), y compris dans de
        # COURTS trous (a partir de trou_min_cache images) que la détection normale ne voit pas
        # faute de points de chaque côté.
        #  - assez de points APRÈS le trou : croisement des deux droites dans le trou
        #  - sinon (balle recachée ou frappée aussitôt) : on utilise la droite d'AVANT et le
        #    déplacement total dans le trou ; l'instant est alors donné avec une plage.
        if cache > 0:
            for seg in self.segments(max_trou=cache):
                T = self.frames[seg].astype(float)
                Y, X = self.y[seg], self.x[seg]
                for i in range(len(seg) - 1):
                    trou = T[i + 1] - T[i] - 1
                    if not (trou_min_cache <= trou <= cache):
                        continue
                    ta, tb, ya, yb, xa = T[:i + 1], T[i + 1:], Y[:i + 1], Y[i + 1:], X[:i + 1]
                    xb = X[i + 1:]
                    av = np.zeros(len(ta), bool)
                    av[np.where(ta >= ta[-1] - fenetre_cache)[0][-pts_cache:]] = True
                    idx_ap = np.where(tb <= tb[0] + fenetre_cache)[0][:pts_cache]
                    idx_ap = idx_ap[:_jusqu_au_changement(tb[idx_ap], yb[idx_ap])]
                    if av.sum() < min_pts:
                        continue
                    b1, a1, se1 = _droite(ta[av], ya[av], sigma_min)
                    bx1, ax1, _ = _droite(ta[av], xa[av], sigma_min)
                    if abs(b1) > max_vitesse:
                        continue

                    deux_droites = False
                    if len(idx_ap) >= min_pts:
                        ap = np.zeros(len(tb), bool)
                        ap[idx_ap] = True
                        b2, a2, se2 = _droite(tb[ap], yb[ap], sigma_min)
                        if abs(b2) <= max_vitesse and abs(b1 - b2) > 1e-6:
                            ts = (a2 - a1) / (b1 - b2)
                            # le croisement doit tomber DANS le trou (la balle y est invisible)
                            if ta[-1] - 0.5 <= ts <= tb[0] + 0.5:
                                deux_droites = True
                    if deux_droites:
                        saut = b1 - b2
                        bx2, ax2, _ = _droite(tb[ap], xb[ap], sigma_min)
                        cands.append({"frame": float(ts), "frame_proche": int(round(ts)),
                                      "x": float(0.5 * ((bx1 * ts + ax1) + (bx2 * ts + ax2))),
                                      "y": float(0.5 * ((b1 * ts + a1) + (b2 * ts + a2))),
                                      "saut": float(saut), "z": float(saut / np.hypot(se1, se2)),
                                      "vy_avant": float(b1), "vy_apres": float(b2),
                                      "vx_avant": float(bx1), "vx_apres": float(bx2),
                                      "y_max": bool(b1 > 0 > b2), "cache": True, "plage": None,
                                      "type": "rebond"})
                    else:
                        # peu de points fiables après : méthode par le déplacement (balle qui
                        # descend). y(t) = y1 + b1*(t-t1) avant le rebond, puis vitesse r*b1 ;
                        # r est inconnu (de -0,3 à +0,2 sur les rebonds proches des données),
                        # d'où une plage d'instants plutôt qu'une valeur unique.
                        t1, t2 = float(ta[-1]), float(tb[0])
                        y1 = float(ya[-1])
                        depl = float(yb[0]) - y1
                        if b1 < vitesse_min_cache or depl <= 0:
                            continue             # (depl <= 0 : la balle remonte = frappe, pas ce cas)
                        if depl / (t2 - t1) > 0.6 * b1:      # pas de ralentissement net
                            continue

                        def _tb_brut(r):
                            return t1 + (depl - r * b1 * (t2 - t1)) / (b1 * (1 - r))

                        def _tb(r):
                            return min(max(_tb_brut(r), t1), t2)
                        if _tb_brut(-0.4) < t1 - 0.25:   # même avec r le plus favorable, le rebond
                            continue                      # serait AVANT le trou : incohérent
                        lo, hi = sorted((_tb(0.4), _tb(-0.4)))
                        ts = 0.5 * (lo + hi)                  # milieu de la plage
                        cands.append({"frame": float(ts), "frame_proche": int(round(ts)),
                                      "x": float(xa[-1] + bx1 * (ts - t1)),
                                      "y": float(y1 + b1 * (ts - t1)),
                                      "saut": float(b1), "z": float(b1 / se1),
                                      "vy_avant": float(b1), "vy_apres": float("nan"),
                                      "vx_avant": float(bx1), "vx_apres": float("nan"),
                                      "y_max": False, "cache": True, "plage": (float(lo), float(hi)),
                                      "type": "rebond"})

        # on garde les sauts élevés, un seul par voisinage (suppression des non-maxima)
        gard = []
        for c in cands:
            if c["saut"] >= min_saut and c["z"] >= min_z:
                gard.append(c)
            elif (c["saut"] <= -min_saut_frappe and c["z"] <= -min_z and c["vy_avant"] < 0
                  and (not np.isfinite(c["vy_apres"]) or c["vy_apres"] > 0)
                  and np.isfinite(c["vx_apres"])
                  and (c["vx_avant"] * c["vx_apres"] < 0 or abs(c["vx_apres"] - c["vx_avant"]) > 8.0)):
                c["type"] = "frappe"
                gard.append(c)
        cands = gard
        if continuite_x:
            def _ok(c):
                a, b = c["vx_avant"], c["vx_apres"]
                if not (np.isfinite(a) and np.isfinite(b)):
                    return True
                if abs(a) < 1.0 and abs(b) < 1.0:
                    return True
                return a * b > 0 and 0.4 <= b / a <= 1.6
            cands = [c for c in cands if c["type"] == "frappe" or _ok(c)]
        cands.sort(key=lambda c: -abs(c["saut"]))
        gardes = []
        for c in cands:
            if all(abs(c["frame"] - g["frame"]) >= ecart_min for g in gardes):
                gardes.append(c)
        return sorted(gardes, key=lambda c: c["frame"])

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame({
            "frame": self.frames.astype(int),
            "x": self.x.astype(float),
            "y": self.y.astype(float),
            "visible": np.ones(len(self.frames), dtype=int),
        })

    def filtrer_aberrations(self, court=None, v_max_px=140.0,
                            x_bounds=(-2.0, 13.0), y_bounds=(-20.0, 40.0)):
        """Retourne une nouvelle Balle sans les sauts aberrants (> v_max_px/frame)
        ni les points hors zone de jeu en mètres quand `court` est fourni."""
        if len(self.frames) < 2:
            return Balle(self.frames, self.x, self.y, fps=self.fps)

        garder = [0]
        prev_idx = 0
        H = getattr(court, "H", None) if court is not None else None

        for i in range(1, len(self.frames)):
            dt = float(self.frames[i] - self.frames[prev_idx])
            if dt <= 0:
                dt = 1.0
            dist = float(np.hypot(self.x[i] - self.x[prev_idx], self.y[i] - self.y[prev_idx]))
            v_px = dist / dt

            hors_zone = False
            if H is not None:
                xm, ym = court.pixel_to_court([[self.x[i], self.y[i]]])[0]
                if not (x_bounds[0] <= float(xm) <= x_bounds[1] and y_bounds[0] <= float(ym) <= y_bounds[1]):
                    hors_zone = True

            if v_px > v_max_px or (hors_zone and v_px > 60.0):
                continue
            garder.append(i)
            prev_idx = i

        idx = np.asarray(garder, dtype=int)
        return Balle(self.frames[idx], self.x[idx], self.y[idx], fps=self.fps)

    def estimer_vy_autour(self, frame_evt, fenetre_s=0.12):
        """Estime vy_avant et vy_apres (en px/frame) autour de `frame_evt`."""
        if len(self.frames) < 2:
            return None, None
        df_w = max(2, int(round(fenetre_s * self.fps)))
        m_av = (self.frames >= frame_evt - df_w * 2) & (self.frames <= frame_evt - 1)
        m_ap = (self.frames >= frame_evt + 1) & (self.frames <= frame_evt + df_w * 2)

        vy_av = None
        vy_ap = None
        if m_av.sum() >= 2:
            dt = float(self.frames[m_av][-1] - self.frames[m_av][0])
            if dt > 0:
                vy_av = float(self.y[m_av][-1] - self.y[m_av][0]) / dt
        if m_ap.sum() >= 2:
            dt = float(self.frames[m_ap][-1] - self.frames[m_ap][0])
            if dt > 0:
                vy_ap = float(self.y[m_ap][-1] - self.y[m_ap][0]) / dt
        return vy_av, vy_ap