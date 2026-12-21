"""rebond_cache.py — rebond du service caché par le filet (service du joueur PROCHE).

Problème : un service qui retombe juste derrière le filet est masqué par le filet vu de la caméra.
La balle disparaît (trou de détection), puis réapparaît plus loin, déjà remontée. Le détecteur de
rebond prend alors le premier point visible après le trou pour le rebond du service : sa position est
trop loin (au-delà de la ligne de service) et le service est jugé FAUTE à tort.

Règle : ce n'est PAS un rebond observé mais un rebond caché. On accepte « service bon, rebond caché »
seulement si TOUTES ces conditions sont réunies (sinon None, et le verdict normal s'applique) :
  1. service du joueur proche (côté lointain, le rebond est du côté caméra du filet : jamais caché) ;
  2. aucun contact filet détecté par ailleurs (pas de let, pas de balle dans le filet) ;
  3. un trou de TROU_MIN à TROU_MAX images manquantes, après l'impact, qui se termine au « rebond »
     détecté (à 3 images près) : ce rebond est le premier point visible après le trou. La balle réapparaît
     au moins EMERGENCE_MIN images après l'impact (le temps d'atteindre le filet) et au plus EMERGENCE_MAX ;
  4. la balle disparaît DANS la zone du filet (en hauteur d'image) et réapparaît AU-DELÀ du haut du filet :
     un let, lui, réapparaît dans la zone du filet, ralenti ;
  5. aucun rebond visible entre l'impact et le trou ;
  6. la balle franchit le filet à l'intérieur des lignes de simple (à MARGE_LATERALE_M près) : une
     balle qui passe à côté ne peut pas retomber dans le carré de service.
Le résultat est une INFÉRENCE, pas une mesure : le service est marqué `confiance = "faible"` et
la raison est écrite dans detail_faute. Il n'est jamais déclaré bon en silence.
"""
import numpy as np

try:                                              # dans service.py ces noms existent déjà
    from models.court import COULOIR, LARGEUR_DOUBLE
except ImportError:                               # exécution isolée
    LARGEUR_DOUBLE = 10.97
    COULOIR = (10.97 - 8.23) / 2

TROU_MIN = 3                 # images manquantes minimum pour parler de trou
TROU_MAX = 25
EMERGENCE_MIN = 10           # la balle réapparaît au moins 10 images après l'impact (distance serveur-filet ~12 m)
EMERGENCE_MAX = 35
BANDE_HAUT_PX = 110.0        # le filet occupe ~110 px au-dessus de sa ligne au sol (comme detecter_contact_filet)
MARGE_SORTIE_PX = 20.0       # « au-delà du haut du filet » = au moins BANDE_HAUT - 20 px au-dessus de la ligne
MARGE_ENTREE_PX = 60.0       # avant le trou, la balle est au plus 60 px sous la ligne du filet au sol
MARGE_LATERALE_M = 0.30


def trous_apres_impact(vis, f_impact, fenetre=40, mini=3):
    """Liste (frame_dernier_point_visible, frame_premier_point_suivant) des trous > `mini` images manquantes
    après l'impact. Sert au diagnostic : on voit tout de suite s'il y a un trou à l'endroit du rebond."""
    fr = vis["frame"].to_numpy(int)
    out = []
    for k in range(1, len(fr)):
        if fr[k] > f_impact and fr[k - 1] >= f_impact and fr[k - 1] <= f_impact + fenetre \
                and fr[k] - fr[k - 1] - 1 >= mini:
            out.append((int(fr[k - 1]), int(fr[k])))
    return out


def rebond_cache_par_filet(vis, rebond, f_impact, court, filet=None, cote="proche"):
    """Voir le docstring du module. vis : points visibles (frame, x, y) triés, SANS points interpolés.
    Retourne None, ou un dict décrivant le trou qui masque le rebond."""
    if cote != "proche" or rebond is None or court is None or filet is not None:
        return None
    f_reb = int(rebond.get("frame_rebond") or rebond.get("frame") or 0)
    if f_reb <= 0 or len(vis) < 4:
        return None
    fr = vis["frame"].to_numpy(int)
    xs = vis["x"].to_numpy(float)
    ys = vis["y"].to_numpy(float)

    for k in range(1, len(fr)):
        manquantes = int(fr[k] - fr[k - 1] - 1)
        if not (TROU_MIN <= manquantes <= TROU_MAX):
            continue
        if fr[k - 1] <= f_impact + 1:                        # trou collé à l'impact : rien à extrapoler
            continue
        if not (EMERGENCE_MIN <= fr[k] - f_impact <= EMERGENCE_MAX):
            continue
        if not (0 <= f_reb - fr[k] <= 3):                    # le « rebond » doit être le point qui suit le trou
            continue
        # 5. un rebond visible AVANT le trou ? alors le premier rebond n'est pas caché
        #    (détecté simplement : la balle redescend puis remonte avant le trou)
        seg = (fr > f_impact) & (fr <= fr[k - 1])
        if seg.sum() >= 4:
            y_seg = ys[seg]
            if int(np.argmax(y_seg)) not in (0, len(y_seg) - 1) and (y_seg.max() - y_seg[-1]) > 25.0 \
                    and (y_seg.max() - y_seg[0]) > 25.0:
                continue
        # 4. entrée dans la zone du filet, sortie au-delà de son haut
        y_net_a = court.y_filet_px(xs[k - 1])
        y_net_b = court.y_filet_px(xs[k])
        entre = (y_net_a - BANDE_HAUT_PX) <= ys[k - 1] <= (y_net_a + MARGE_ENTREE_PX)
        sort = ys[k] <= y_net_b - (BANDE_HAUT_PX - MARGE_SORTIE_PX)
        if not (entre and sort):
            continue
        # 6. franchissement du filet dans les lignes de simple
        y_c = y_net_a - 0.5 * BANDE_HAUT_PX                   # hauteur d'image où la balle passe au-dessus du filet
        t = float(np.clip((ys[k - 1] - y_c) / max(ys[k - 1] - ys[k], 1e-6), 0.0, 1.0))
        x_c = xs[k - 1] + t * (xs[k] - xs[k - 1])
        xm = float(court.pixel_to_court([[x_c, court.y_filet_px(x_c)]])[0][0])
        x_min, x_max = COULOIR, LARGEUR_DOUBLE - COULOIR
        if xm < x_min - MARGE_LATERALE_M or xm > x_max + MARGE_LATERALE_M:
            continue
        limite = (abs(xm - x_min) <= MARGE_LATERALE_M) or (abs(xm - x_max) <= MARGE_LATERALE_M)
        return {
            "frame_debut_trou": int(fr[k - 1]),
            "frame_fin_trou": int(fr[k]),
            "manquantes": manquantes,
            "x_filet_m": round(xm, 2),
            "limite_laterale": bool(limite),
        }
    return None


def texte_rebond_cache(cache, rebond):
    """Texte pour detail_faute."""
    lim = " [LIMITE : passe à moins de 30 cm de la ligne de côté]" if cache["limite_laterale"] else ""
    return (f"ok_rebond_cache_par_filet(trou f{cache['frame_debut_trou']}-f{cache['frame_fin_trou']}, "
            f"{cache['manquantes']} img, franchit le filet à x={cache['x_filet_m']:.2f} m, "
            f"confiance faible){lim} | rebond_apres_trou_ignore f{int(rebond.get('frame_rebond') or 0)}")