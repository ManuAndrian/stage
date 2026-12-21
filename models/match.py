# score.py — score de jeux à partir des événements fusionnés (separation.py + service.py)
#
# Usage :
#   from match import preparer_pour_score
#   from score import afficher_score
#   classes_score = preparer_pour_score(classes, fps=fps)
#   afficher_score(classes_score, fps=fps)
#
# Principe : UNE seule liste de points, construite sans double comptage, puis un moteur
# de score de jeux (points -> jeux, alternance du service). Pas de sets pour l'instant.
# Rien n'est corrigé en silence : les incohérences sont renvoyées dans `alertes`.

POINTS_TENNIS = [0, 15, 30, 40]
ADV = {"proche": "lointain", "lointain": "proche"}

# ---------------------------------------------------------------------------
# 1) Liste unique des points (service + échange), sans doublon
# ---------------------------------------------------------------------------

def points_depuis_classes(classes, fps=30.0, ecart_min_s=1.5, ecart_apres_service_s=4.0):
    """Retourne (points, alertes). Chaque point : {image, gagnant, source, raison}.

    - événement issu du service (source == "service") : le point vient de
      `point_gagnant` (ace ou double faute), jamais des drapeaux d'échange ;
    - autre rebond : double rebond (faute_point) ou balle dehors, comme match.py ;
    - deux points trop proches (< ecart_min_s) sont un seul point ;
    - un rebond d'échange qui donne le même gagnant juste après un point de service
      (2e rebond d'un ace, par exemple) est le même point, pas un nouveau.
    """
    fps = max(float(fps or 30.0), 1e-6)
    points, alertes = [], []

    # Un point d'echange ne peut exister qu'apres une frappe : les rebonds
    # de preparation de service (avant le lancer) n'ont pas de frappe
    # recente -> on ignore leur faute_point / verdict dehors
    # (ex. match1 images 689 et 985).
    images_frappes = [
        float(e.get("image", 0.0))
        for e in (classes or [])
        if e.get("type") in ("frappe", "frappe_en_air")
        and not e.get("volee_probable")
        and (e.get("terrain") or {}).get("verdict") != "ignore_volee"
    ]
    images_services = [
        float(e.get("image", 0.0))
        for e in (classes or [])
        if e.get("source") == "service"
    ]

    def _frappe_recente(img, fenetre=45.0):
        return any(0 <= img - f <= fenetre for f in images_frappes)

    def _apres_service(img, fenetre=60.0):
        return any(0 <= img - f <= fenetre for f in images_services)

    for ev in sorted(classes or [], key=lambda e: float(e.get("image", 0.0))):
        img = float(ev.get("image", 0.0))

        # Préparation / remise en jeu après une faute de service : pas un échange
        if ev.get("ignore_apres_faute"):
            continue

        if ev.get("source") == "service":
            gagnant = ev.get("point_gagnant")
            if gagnant not in ADV:
                continue
            source = "service"
            raison = "double faute" if ev.get("faute_service") is True else "ace"
        elif (ev.get("type") in ("frappe", "frappe_en_air")
              and ev.get("balle_dehors_apres_frappe")):
            cote = ev.get("cote")
            if cote not in ADV:
                continue
            gagnant = ADV[cote]
            raison = ev.get("motif_balle_dehors") or "balle dehors"
            source = "echange"
        elif ev.get("type") == "rebond":
            cote = ev.get("cote")
            if cote not in ADV:
                continue
            # Un double rebond (faute_point) est une preuve de jeu en soi :
            # deux contacts au sol ne peuvent pas être de la préparation.
            # Sa frappe peut dater de plusieurs secondes dans un long échange
            # -> fenêtre élargie à 120 img (~4 s) pour ces fautes seulement.
            fenetre = 120.0 if ev.get("faute_point") else 45.0
            if not (_frappe_recente(img, fenetre) or _apres_service(img)):
                continue
            verdict = (ev.get("terrain") or {}).get("verdict")
            if ev.get("faute_point"):
                gagnant, raison = ADV[cote], ev.get("motif_faute") or "double rebond"
            elif verdict == "dehors" or ev.get("balle_dehors_apres_rebond"):
                gagnant, raison = cote, "balle dehors"
            else:
                continue
            source = "echange"
        else:
            continue

        if points:
            prec = points[-1]
            dt = (img - prec["image"]) / fps
            if dt < ecart_min_s:
                if gagnant != prec["gagnant"]:
                    alertes.append(
                        f"image {img:.0f} : deux points contradictoires à moins de "
                        f"{ecart_min_s} s ({prec['gagnant']} à l'image {prec['image']:.0f}, "
                        f"{gagnant} ici) : le second est ignoré")
                continue
            if (prec["source"] == "service" and source == "echange"
                    and gagnant == prec["gagnant"] and dt < ecart_apres_service_s):
                continue

        points.append({"image": img, "gagnant": gagnant, "source": source, "raison": raison})
    return points, alertes

# ---------------------------------------------------------------------------
# 2) Moteur de score de jeux (pas de sets, pas de jeu décisif)
# ---------------------------------------------------------------------------
class ScoreJeux:
    """Compte les points du jeu en cours et les jeux gagnés. Joueurs : 'proche' et 'lointain'."""

    def __init__(self, premier_serveur="proche", avantage=True):
        if premier_serveur not in ADV:
            raise ValueError("premier_serveur doit valoir 'proche' ou 'lointain'")
        self.avantage = avantage
        self.jeux = {"proche": 0, "lointain": 0}
        self.pts = {"proche": 0, "lointain": 0}
        self.serveur = premier_serveur          # serveur du jeu en cours

    def serveur_courant(self):
        return self.serveur

    def ajouter_point(self, gagnant):
        if gagnant not in ADV:
            raise ValueError(f"gagnant inconnu : {gagnant!r}")
        self.pts[gagnant] += 1
        a, b = self.pts[gagnant], self.pts[ADV[gagnant]]
        gagne = (a >= 4 and a - b >= 2) if self.avantage else (a >= 4)
        if gagne:                                # fin du jeu : on compte, on remet les points à 0,
            self.jeux[gagnant] += 1              # et le service passe à l'autre joueur
            self.pts = {"proche": 0, "lointain": 0}
            self.serveur = ADV[self.serveur]

    def _aff_pts(self, cote):
        a, b = self.pts[cote], self.pts[ADV[cote]]
        if a <= 3 and b <= 3:
            return str(POINTS_TENNIS[a])
        if not self.avantage:
            return "40"
        return "Av" if a > b else "40"

    def etat(self):
        return {
            "jeux": dict(self.jeux),
            "points": {c: self._aff_pts(c) for c in ADV},
            "serveur": self.serveur,
        }

def texte_score(etat):
    """Points du jeu, jeux gagnés, serveur, et rappel du dernier jeu si les points sont à 0-0."""
    p, j = etat["points"], etat["jeux"]
    base = (f"Proche {p['proche']} - {p['lointain']} Lointain | "
            f"jeux {j['proche']}-{j['lointain']} | service : {etat['serveur']}")
    dernier = etat.get("dernier_jeu")
    if dernier and p["proche"] == "0" and p["lointain"] == "0":
        dp = dernier["points"]
        base += f" (dernier jeu : {dp['proche']}-{dp['lointain']} pour {dernier['gagnant']})"
    return base

# ---------------------------------------------------------------------------
# 3) Fonction unique : affiche et renvoie le score
# ---------------------------------------------------------------------------
def afficher_score(classes, fps=30.0, premier_serveur=None, afficher=True, avantage=True):
    """Construit la liste de points, compte les jeux, affiche le score (sans sets).

    classes         : sortie de preparer_pour_score (événements fusionnés)
    premier_serveur : 'proche' / 'lointain' ; sinon déduit du premier service détecté
    avantage        : False = jeu sans avantage (point décisif à 40-40)
    Retourne {"texte", "etat", "points", "alertes"}.
    """ 

    points, alertes = points_depuis_classes(classes, fps=fps)

    services = sorted((e for e in (classes or []) if e.get("source") == "service"
                       and e.get("cote") in ADV), key=lambda e: float(e.get("image", 0.0)))
    if premier_serveur is None:
        premier_serveur = services[0]["cote"] if services else "proche"

    sc = ScoreJeux(premier_serveur=premier_serveur, avantage=avantage)

    k = 0
    for srv in services:
        img = float(srv["image"])
        while k < len(points) and points[k]["image"] < img:
            sc.ajouter_point(points[k]["gagnant"])
            if afficher:
                print(f"      -> score après img {points[k]['image']:.0f} : {texte_score(sc.etat())}")
            k += 1
        attendu = sc.serveur_courant()
        if attendu != srv["cote"]:
            alertes.append(
                f"image {img:.0f} : service détecté côté {srv['cote']} mais le score attend "
                f"{attendu} (point manquant ou en trop avant cette image)")
    while k < len(points):
        sc.ajouter_point(points[k]["gagnant"])
        if afficher:
            print(f"      -> score après img {points[k]['image']:.0f} : {texte_score(sc.etat())}")
        k += 1

    etat = sc.etat()
    texte = texte_score(etat)
    if afficher:
        print("=== SCORE ===")
        for p in points:
            print(f" - image {p['image']:.0f} : +1 {p['gagnant']} ({p['source']} : {p['raison']})")
        if not points:
            print(" - aucun point détecté")
        print(texte)
        for a in alertes:
            print("ALERTE :", a)
    return {"texte": texte, "etat": etat, "points": points, "alertes": alertes}