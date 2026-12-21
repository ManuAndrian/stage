"""
Repérage du terrain de tennis (F6) : homographie pixels <-> plan du court.

Repère du court (en mètres), vu de dessus :
  x : 0 -> 10.97  (gauche -> droite, largeur du double)
  y : 0 -> 23.77  (ligne de fond lointaine -> ligne de fond proche)
Le filet est à y = 11.885.

Les 4 coins à cliquer, dans CET ordre, sur l'image de la caméra :
  1. coin lointain gauche   2. coin lointain droit
  3. coin proche droit      4. coin proche gauche
(par défaut : coins extérieurs du court de double ; kind="singles" pour le simple)

IMPORTANT : l'homographie n'est exacte que pour les points posés AU SOL.
Une balle en l'air donne une fausse position : n'utiliser pixel_to_court
que pour les rebonds et les pieds des joueurs.
"""
import json
import cv2
import numpy as np

LARGEUR_DOUBLE = 10.97
LARGEUR_SIMPLE = 8.23
LONGUEUR = 23.77
COULOIR = (LARGEUR_DOUBLE - LARGEUR_SIMPLE) / 2      # 1.37 m
Y_FILET = LONGUEUR / 2                               # 11.885
Y_SERVICE = 6.40                                     # distance filet -> ligne de service


def coins_court(kind="doubles"):
    """4 coins du court dans le repère en mètres, dans l'ordre des clics."""
    x0, x1 = (0.0, LARGEUR_DOUBLE) if kind == "doubles" else (COULOIR, COULOIR + LARGEUR_SIMPLE)
    return np.float32([[x0, 0], [x1, 0], [x1, LONGUEUR], [x0, LONGUEUR]])


def lignes_court():
    """Segments du court (en mètres) pour dessiner la vérification."""
    xs, xd = COULOIR, LARGEUR_DOUBLE - COULOIR
    ys1, ys2 = Y_FILET - Y_SERVICE, Y_FILET + Y_SERVICE
    xc = LARGEUR_DOUBLE / 2
    return [
        ((0, 0), (LARGEUR_DOUBLE, 0)), ((0, LONGUEUR), (LARGEUR_DOUBLE, LONGUEUR)),   # lignes de fond
        ((0, 0), (0, LONGUEUR)), ((LARGEUR_DOUBLE, 0), (LARGEUR_DOUBLE, LONGUEUR)),   # côtés du double
        ((xs, 0), (xs, LONGUEUR)), ((xd, 0), (xd, LONGUEUR)),                         # côtés du simple
        ((xs, ys1), (xd, ys1)), ((xs, ys2), (xd, ys2)),                               # lignes de service
        ((xc, ys1), (xc, ys2)),                                                       # ligne centrale
        ((0, Y_FILET), (LARGEUR_DOUBLE, Y_FILET)),                                    # filet
    ]


class Court:
    def __init__(self, coins_px, kind="doubles", taille_image=None):
        """
        coins_px : 4 points (x, y) en pixels de la VIDEO ORIGINALE, dans l'ordre des clics.
        taille_image : (largeur, hauteur) de la vidéo, pour contrôle.
        """
        pts = np.float32(coins_px)
        if pts.shape != (4, 2):
            raise ValueError("Il faut exactement 4 points (x, y).")
        if taille_image is not None:
            w, h = taille_image
            if (pts[:, 0] < 0).any() or (pts[:, 1] < 0).any() or (pts[:, 0] > w).any() or (pts[:, 1] > h).any():
                raise ValueError("Un coin est en dehors de l'image : vérifier la mise à l'échelle des clics.")
        # Contrôle de l'ordre : un quadrilatère croisé (en « nœud papillon ») = coins mal ordonnés
        croix = []
        for i in range(4):
            a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
            croix.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
        if not (all(v > 0 for v in croix) or all(v < 0 for v in croix)):
            raise ValueError(
                "Coins dans le mauvais ordre. Ordre attendu : 1 lointain gauche, 2 lointain droit, "
                "3 proche DROIT, 4 proche GAUCHE (on tourne dans le sens des aiguilles d'une montre).")
                
        self.kind = kind
        self.coins_px = pts
        self.H = cv2.getPerspectiveTransform(pts, coins_court(kind))   # pixels -> mètres
        self.H_inv = np.linalg.inv(self.H)                             # mètres -> pixels

    # ---- conversions -------------------------------------------------------
    def pixel_to_court(self, points_px):
        p = np.float32(points_px).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H).reshape(-1, 2)

    def court_to_pixel(self, points_m):
        p = np.float32(points_m).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H_inv).reshape(-1, 2)

    # ---- dedans / dehors ---------------------------------------------------
    def est_dedans(self, point_px, simple=True, marge=0.0):
        """True si le point (au sol) est dans le court. marge en mètres (>0 = tolérant)."""
        x, y = self.pixel_to_court(point_px)[0]
        x0, x1 = (COULOIR, COULOIR + LARGEUR_SIMPLE) if simple else (0.0, LARGEUR_DOUBLE)
        return (x0 - marge <= x <= x1 + marge) and (-marge <= y <= LONGUEUR + marge)

    # ---- repères utiles aux autres classes ---------------------------------
    def cote(self, pos_m):
        """"proche" (côté caméra, y >= filet) ou "lointain" pour une position en mètres."""
        return "proche" if pos_m[1] >= Y_FILET else "lointain"

    def distance_au_filet(self, pos_m):
        """Distance (m) entre une position en mètres et la ligne du filet."""
        return abs(pos_m[1] - Y_FILET)

    def y_filet_px(self, x_px):
        """Hauteur (y en pixels) de la ligne du filet au sol à l'abscisse x_px."""
        (xa, ya), (xb, yb) = self.court_to_pixel([(0.0, Y_FILET), (LARGEUR_DOUBLE, Y_FILET)])
        if abs(xb - xa) < 1e-6:
            return float(ya)
        return float(ya + (float(x_px) - xa) * (yb - ya) / (xb - xa))

    def distance_au_bord(self, x_m, y_m, simple=True):
        """Distance (m) du point au bord du court : > 0 dedans, < 0 dehors."""
        x0, x1 = (COULOIR, COULOIR + LARGEUR_SIMPLE) if simple else (0.0, LARGEUR_DOUBLE)
        return float(min(x_m - x0, x1 - x_m, y_m - 0.0, LONGUEUR - y_m))

    @staticmethod
    def _verdict_distance(dist_m, marge=0.25):
        if dist_m > marge:
            return "dedans"
        if dist_m < -marge:
            return "dehors"
        return "limite"

    def verdict_point(self, x_px, y_px, plage=None, evt=None, simple=True, marge=0.25):
        """Retourne position en mètres, distance au bord et verdict ('dedans', 'dehors', 'limite')."""
        xm, ym = self.pixel_to_court([[x_px, y_px]])[0]
        xm, ym = float(xm), float(ym)
        dist = self.distance_au_bord(xm, ym, simple=simple)
        verdict = self._verdict_distance(dist, marge=marge)

        if plage is not None and evt is not None:
            f0 = float(evt.get("frame", 0.0))
            vx_av = float(evt.get("vx_avant", 0.0) or 0.0)
            vy_av = float(evt.get("vy_avant", 0.0) or 0.0)
            for t_frame in plage:
                px = float(x_px) + vx_av * (float(t_frame) - f0)
                py = float(y_px) + vy_av * (float(t_frame) - f0)
                xb, yb = self.pixel_to_court([[px, py]])[0]
                if self._verdict_distance(self.distance_au_bord(float(xb), float(yb), simple=simple), marge=marge) != verdict:
                    verdict = "limite"
                    break

        return {
            "X": xm,
            "Y": ym,
            "distance_bord_m": dist,
            "verdict": verdict,
        }

    # ---- vérification visuelle ---------------------------------------------
    def dessiner(self, frame, couleur=(0, 255, 255)):
        """Superpose les lignes du court sur une image : doit coller aux vraies lignes."""
        out = frame.copy()
        for a, b in lignes_court():
            pa, pb = self.court_to_pixel([a, b])
            cv2.line(out, tuple(int(v) for v in pa), tuple(int(v) for v in pb), couleur, 2)
        for i, (x, y) in enumerate(self.coins_px, 1):
            cv2.circle(out, (int(x), int(y)), 6, (0, 0, 255), -1)
            cv2.putText(out, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return out

    def vue_dessus(self, points_m=(), px_par_m=40):
        """Image du court vu de dessus, avec des points (en mètres) éventuels."""
        W, H = int((LARGEUR_DOUBLE + 2) * px_par_m), int((LONGUEUR + 2) * px_par_m)
        img = np.full((H, W, 3), (160, 90, 40), np.uint8)
        f = lambda p: (int((p[0] + 1) * px_par_m), int((p[1] + 1) * px_par_m))
        for a, b in lignes_court():
            cv2.line(img, f(a), f(b), (255, 255, 255), 2)
        for p in points_m:
            cv2.circle(img, f(p), 6, (0, 255, 255), -1)
        return img

    # ---- sauvegarde ----------------------------------------------------------
    def save(self, chemin):
        with open(chemin, "w") as fh:
            json.dump({"kind": self.kind, "coins_px": self.coins_px.tolist()}, fh)

    @classmethod
    def load(cls, chemin):
        with open(chemin) as fh:
            d = json.load(fh)
        return cls(d["coins_px"], d["kind"])


def mettre_a_l_echelle(clics, taille_affichee, taille_video):
    """Convertit des clics faits sur une image affichée (canvas du navigateur)
    en pixels de la vidéo originale. Indispensable côté interface web."""
    sx = taille_video[0] / taille_affichee[0]
    sy = taille_video[1] / taille_affichee[1]
    return [(x * sx, y * sy) for x, y in clics]


# ---- utilisation en ligne de commande : python court.py video.mp4 --------------
if __name__ == "__main__":
    import sys
    # chemin donné en argument, sinon la vidéo par défaut du projet
    # 2e argument optionnel : numéro d'image à afficher (défaut 0)
    chemin_video = sys.argv[1] if len(sys.argv) > 1 else "OutPut_Videos\\video.mp4"
    frame_debut = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    cap = cv2.VideoCapture(chemin_video)
    if frame_debut:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_debut)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Impossible de lire la vidéo.")
    h, w = frame.shape[:2]
    # Réduit l'affichage pour tenir à l'écran ; les clics sont reconvertis en pixels vidéo
    echelle = min(1600 / w, 900 / h, 1.0)
    disp_w, disp_h = int(w * echelle), int(h * echelle)
    clics = []          # en pixels de la VIDÉO
    clics_aff = []      # en pixels de l'AFFICHAGE
    noms = ["1 lointain GAUCHE", "2 lointain DROIT", "3 proche DROIT", "4 proche GAUCHE"]

    def souris(evt, x, y, *_):
        if evt == cv2.EVENT_LBUTTONDOWN and len(clics_aff) < 4:
            clics_aff.append((x, y))
            clics.append((x / echelle, y / echelle))

    cv2.namedWindow("Cliquer les 4 coins (q = quitter)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Cliquer les 4 coins (q = quitter)", disp_w, disp_h)
    cv2.setMouseCallback("Cliquer les 4 coins (q = quitter)", souris)
    while True:
        vue = cv2.resize(frame, (disp_w, disp_h)) if echelle < 1.0 else frame.copy()
        for px, py in clics_aff:
            cv2.circle(vue, (int(px), int(py)), 6, (0, 0, 255), -1)
        msg = "Cliquer : " + noms[len(clics_aff)] if len(clics_aff) < 4 else "OK - touche q pour valider"
        cv2.putText(vue, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow("Cliquer les 4 coins (q = quitter)", vue)
        if cv2.waitKey(30) & 0xFF == ord("q") and len(clics) == 4:
            break
    cv2.destroyAllWindows()
    court = Court(clics, "doubles", (w, h))
    court.save("court.json")
    cv2.imwrite("verification_court.jpg", court.dessiner(frame))
    print("Enregistré : court.json et verification_court.jpg")