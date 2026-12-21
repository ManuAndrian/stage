"""extraction_score.py — de `classes` (separation.separer) + services (service.py) vers `donnees`.

VERSION ALIGNÉE SUR separation.py : les POINTS ne sont plus décidés ici. Ils viennent de
`points_depuis_classes` (match.py), exactement la liste utilisée par `afficher_score` à la fin de
separation.py. Ce module ne fait plus que :
    - traduire "proche"/"lointain" en personne "A"/"B" (via `identite`, valable après changement de camp),
    - alimenter le moteur de score (jeux, sets, jeu décisif),
    - produire les structures attendues par score_vers_base.

`donnees` est l'objet attendu par score_vers_base :
    donnees.sets    -> [{set_number, player_a_games, player_b_games}]
    donnees.jeux    -> [{set_number, game_number, server_id, is_tie_break, player_a_points,
                         player_b_points, winner_id, final_score_a, final_score_b}]
    donnees.points  -> [{set_number, game_number, point_number, winner_id, score_a, score_b,
                         reason, frame_index}]
    donnees.winner_id, donnees.status
    (en plus : donnees.alertes, donnees.points_indetermines, donnees.serveur_initial)

CONVENTIONS :
  - ids      : "A" et "B" = noms des joueurs du suivi. `id_a` / `id_b` les traduisent.
  - points   : score_a / score_b = affichage APRÈS le point ("0","15","30","40","AD"). Pour le point
               qui gagne le jeu : le gagnant affiche MARQUEUR_JEU ("G"), le perdant son score.
               En jeu décisif : les compteurs.
  - jeux     : player_*_points = points gagnés (entiers). final_score_* = affichage juste AVANT le
               dernier point ; en jeu décisif, les compteurs finaux. Le jeu en cours est inclus
               avec winner_id = None.
  - status   : "completed" si le match est fini, sinon "in_progress".

NOTE : le moteur gère le jeu décisif et les sets, alors que score.py (afficher_score) compte les jeux
seulement. Les deux sont identiques tant qu'on n'atteint pas 6-6 / la fin d'un set.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

try:
    from .match import points_depuis_classes
except ImportError:
    from match import points_depuis_classes   # même module que celui importé par separation.py

NOMS = ("A", "B")
STATUS_TERMINE = "completed"
STATUS_EN_COURS = "in_progress"
MARQUEUR_JEU = "G"
TOL_SERVICE_FRAMES = 2             # un point d'image >= impact_service - 2 appartient à ce service
_PTS = ("0", "15", "30", "40")

def _autre(j):
    return "B" if j == "A" else "A"


def _autre_cote(c):
    return "lointain" if c == "proche" else "proche"

def _fini(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))

# ===================================================================================== règles
@dataclass
class ReglesMatch:
    sets_gagnants: int = 2               # 2 = meilleur des 3 sets
    jeux_par_set: int = 6
    jeu_decisif: bool = True             # tie-break à jeux_par_set - jeux_par_set
    jeu_decisif_dernier_set: bool = True  # False : le dernier set se joue sans tie-break
    points_jeu_decisif: int = 7


def affichage_points(pa, pb, jeu_decisif=False):
    """Affichage tennis d'un état NON terminé (pa, pb = points gagnés dans le jeu)."""
    if jeu_decisif:
        return str(pa), str(pb)
    if pa >= 3 and pb >= 3:
        if pa == pb:
            return "40", "40"
        return ("AD", "40") if pa > pb else ("40", "AD")
    return _PTS[min(pa, 3)], _PTS[min(pb, 3)]

# ===================================================================================== sortie
@dataclass
class DonneesScore:
    sets: list = field(default_factory=list)
    jeux: list = field(default_factory=list)
    points: list = field(default_factory=list)
    winner_id: object = None
    status: str = STATUS_EN_COURS
    alertes: list = field(default_factory=list)
    points_indetermines: list = field(default_factory=list)
    serveur_initial: str = "A"

    def to_dict(self):
        return {"sets": self.sets, "jeux": self.jeux, "points": self.points,
                "winner_id": self.winner_id, "status": self.status}


# ===================================================================================== moteur de score
class MoteurScore:
    """Marque les points un par un. Garantit la cohérence : jeux, sets, serveur, jeu décisif."""

    def __init__(self, serveur_initial="A", regles=None, id_a="A", id_b="B"):
        self.r = regles or ReglesMatch()
        self.ids = {"A": id_a, "B": id_b}
        self.serveur_initial = serveur_initial
        self.sets_gagnes = {"A": 0, "B": 0}
        self.set_no, self.game_no = 1, 1
        self.jeux = {"A": 0, "B": 0}
        self.pts = {"A": 0, "B": 0}
        self.n_pts_jeu = 0
        self.serveur_jeu = serveur_initial          # serveur au début du jeu courant
        self.tb = False
        self.termine, self.gagnant = False, None
        self.rows_points, self.rows_jeux, self.rows_sets = [], [], []
        self.alertes = []

    # ------------------------------------------------------------------ règles
    def _dernier_set(self):
        g = self.r.sets_gagnants - 1
        return self.sets_gagnes["A"] == g and self.sets_gagnes["B"] == g

    def _jeu_decisif_prevu(self):
        n = self.r.jeux_par_set
        return (self.r.jeu_decisif and self.jeux["A"] == n and self.jeux["B"] == n
                and (not self._dernier_set() or self.r.jeu_decisif_dernier_set))

    def _jeu_fini(self):
        pa, pb = self.pts["A"], self.pts["B"]
        seuil = self.r.points_jeu_decisif if self.tb else 4
        return max(pa, pb) >= seuil and abs(pa - pb) >= 2

    def serveur_attendu(self):
        if not self.tb:
            return self.serveur_jeu
        k = (self.n_pts_jeu + 1) // 2               # jeu décisif : 1 point, puis 2 par joueur en alternance
        return self.serveur_jeu if k % 2 == 0 else _autre(self.serveur_jeu)

    # ------------------------------------------------------------------ un point
    def point(self, gagnant, raison, frame=None, serveur_detecte=None):
        if self.termine:
            self.alertes.append(f"point après la fin du match ignoré (image {frame}, {raison})")
            return False
        if gagnant not in NOMS:
            self.alertes.append(f"point ignoré : gagnant inconnu ({gagnant!r}, image {frame})")
            return False
        if self.n_pts_jeu == 0:
            self.tb = self._jeu_decisif_prevu()
        attendu = self.serveur_attendu()
        if serveur_detecte in NOMS and serveur_detecte != attendu:
            self.alertes.append(
                f"image {frame} : serveur détecté {serveur_detecte} ≠ serveur attendu {attendu} "
                f"(set {self.set_no}, jeu {self.game_no}) : jeu manquant ou mauvais serveur ?")

        avant = affichage_points(self.pts["A"], self.pts["B"], self.tb)
        self.pts[gagnant] += 1
        self.n_pts_jeu += 1
        fini = self._jeu_fini()
        if not fini:
            sa, sb = affichage_points(self.pts["A"], self.pts["B"], self.tb)
        elif self.tb:
            sa, sb = str(self.pts["A"]), str(self.pts["B"])
        else:
            perdant = _autre(gagnant)
            aff = {gagnant: MARQUEUR_JEU, perdant: _PTS[min(self.pts[perdant], 3)]}
            sa, sb = aff["A"], aff["B"]
        self.rows_points.append({
            "set_number": self.set_no, "game_number": self.game_no, "point_number": self.n_pts_jeu,
            "winner_id": self.ids[gagnant], "score_a": sa, "score_b": sb, "reason": raison,
            "frame_index": None if frame is None else int(frame)})
        if fini:
            self._clore_jeu(gagnant, avant)
        return True

    def _clore_jeu(self, g, avant):
        fa, fb = (str(self.pts["A"]), str(self.pts["B"])) if self.tb else avant
        self.rows_jeux.append({
            "set_number": self.set_no, "game_number": self.game_no,
            "server_id": self.ids[self.serveur_jeu], "is_tie_break": self.tb,
            "player_a_points": self.pts["A"], "player_b_points": self.pts["B"],
            "winner_id": self.ids[g], "final_score_a": fa, "final_score_b": fb})
        self.jeux[g] += 1
        depart = self.serveur_jeu
        self.pts = {"A": 0, "B": 0}
        self.n_pts_jeu, self.tb = 0, False
        self.serveur_jeu = _autre(depart)           # le service alterne à chaque jeu (jeu décisif = un jeu)
        self.game_no += 1
        if self._set_fini(g):
            self._clore_set(g)

    def _set_fini(self, g):
        n = self.r.jeux_par_set
        a, b = self.jeux["A"], self.jeux["B"]
        if max(a, b) == n + 1 and min(a, b) == n:     # 7-6 après jeu décisif
            return True
        return max(a, b) >= n and abs(a - b) >= 2

    def _clore_set(self, g):
        self.rows_sets.append({"set_number": self.set_no, "player_a_games": self.jeux["A"],
                               "player_b_games": self.jeux["B"]})
        self.sets_gagnes[g] += 1
        if self.sets_gagnes[g] >= self.r.sets_gagnants:
            self.termine, self.gagnant = True, g
            return
        self.set_no += 1
        self.game_no = 1
        self.jeux = {"A": 0, "B": 0}

    # ------------------------------------------------------------------ sortie
    def resume(self):
        d = DonneesScore(serveur_initial=self.serveur_initial)
        d.points = list(self.rows_points)
        d.jeux = list(self.rows_jeux)
        d.sets = list(self.rows_sets)
        if not self.termine and self.n_pts_jeu > 0:         # jeu en cours : inclus, winner_id = None
            sa, sb = affichage_points(self.pts["A"], self.pts["B"], self.tb)
            d.jeux.append({
                "set_number": self.set_no, "game_number": self.game_no,
                "server_id": self.ids[self.serveur_jeu], "is_tie_break": self.tb,
                "player_a_points": self.pts["A"], "player_b_points": self.pts["B"],
                "winner_id": None, "final_score_a": sa, "final_score_b": sb})
        if not self.termine and (self.jeux["A"] or self.jeux["B"] or self.n_pts_jeu):
            d.sets.append({"set_number": self.set_no, "player_a_games": self.jeux["A"],
                           "player_b_games": self.jeux["B"]})
        d.winner_id = self.ids[self.gagnant] if self.termine else None
        d.status = STATUS_TERMINE if self.termine else STATUS_EN_COURS
        d.alertes = list(self.alertes)
        return d


# ===================================================================================== services
def _f_impact(s):
    f = s.get("frame_impact_approx", s.get("image"))
    return None if not _fini(f) else int(f)


def _services_depuis_classes(classes):
    return [c for c in classes if c.get("source") == "service" or c.get("numero_service")]


def _joueur_du_cote(cote, s, defaut):
    srv = s.get("serveur")
    if srv in NOMS and s.get("cote") in ("proche", "lointain"):
        return srv if cote == s["cote"] else _autre(srv)
    return defaut[cote]


# ===================================================================================== extraction
def extraire_score(classes, services=None, fps=30.0, regles=None, serveur_initial=None,
                   id_a="A", id_b="B", joueur_proche_defaut="A", identite=None):
    """classes : sortie de separation.separer, puis fusion avec les services (analyser_avec_services),
    et idéalement ignorer_apres_faute_service. Ce sont les MÊMES `classes` que celles passées à
    afficher_score. Retourne DonneesScore.

    Les points sont ceux de `points_depuis_classes` ; ici on ne fait que les attribuer à une personne
    (A/B) et les compter.

    identite : IdentiteJoueurs (id_joueur.py). Avec elle, "A" et "B" sont des PERSONNES reconnues à leur
    tenue, valables après un changement de camp. Sans elle, les noms du suivi (noms de POSITION) sont
    pris pour des personnes : à n'utiliser que sans changement de camp."""
    classes = list(classes or [])
    if services is None:
        services = _services_depuis_classes(classes)
    services = [s for s in services if _f_impact(s) is not None and s.get("cote") in ("proche", "lointain")]
    services = sorted(services, key=_f_impact)
    defaut = {"proche": joueur_proche_defaut, "lointain": _autre(joueur_proche_defaut)}

    alertes = []
    mapping = dict(defaut)                       # {"proche": personne, "lointain": personne}
    memo_ident = {"vu_none": False}

    def personne(cote, s):
        """Personne ("A"/"B") qui se trouve du côté `cote` au moment du service s."""
        nonlocal mapping
        if identite is None:
            return _joueur_du_cote(cote, s, defaut)
        f_toss = s.get("frame_toss")
        f = int(f_toss) if _fini(f_toss) else _f_impact(s)
        m = identite.mapping(f) or identite.mapping(_f_impact(s))
        if m is not None:
            mapping = {"proche": m["proche"], "lointain": m["lointain"]}
            memo_ident["vu_none"] = False
        elif not memo_ident["vu_none"]:
            alertes.append(f"image {f} : identité des joueurs indéterminée (tenues proches, joueurs masqués ou "
                           "données insuffisantes) : dernier mapping conservé")
            memo_ident["vu_none"] = True
        return mapping[cote]

    if serveur_initial not in NOMS:
        if services:
            if identite is not None:
                serveur_initial = personne(services[0]["cote"], services[0])
            else:
                premier = next((s for s in services if s.get("serveur") in NOMS), None)
                serveur_initial = premier["serveur"] if premier else defaut[services[0]["cote"]]
        else:
            serveur_initial = "A"
    moteur = MoteurScore(serveur_initial, regles, id_a, id_b)

    # --- Points : exactement ceux de separation.py / afficher_score -------------------------------
    pts, alertes_pts = points_depuis_classes(classes, fps=fps)
    alertes.extend(alertes_pts)

    def service_en_vigueur(img):
        """Dernier service dont l'impact est <= img (à TOL près), sinon le premier."""
        prec = None
        for s in services:
            if _f_impact(s) <= img + TOL_SERVICE_FRAMES:
                prec = s
            else:
                break
        return prec or (services[0] if services else None)

    def qui(cote, img):
        s = service_en_vigueur(img)
        return personne(cote, s) if s is not None else defaut[cote]

    def marquer(p):
        moteur.point(qui(p["gagnant"], p["image"]), p["raison"], p["image"])

    k = 0
    for s in services:
        f_s = float(_f_impact(s))
        # points gagnés AVANT ce service (strictement), comme afficher_score
        while k < len(pts) and pts[k]["image"] < f_s:
            marquer(pts[k])
            k += 1
        # même contrôle que afficher_score : le serveur attendu correspond-il au service vu ?
        attendu = moteur.serveur_attendu()
        vu = personne(s["cote"], s)
        if vu != attendu and not moteur.termine:
            alertes.append(
                f"image {f_s:.0f} : service détecté pour {vu} mais le score attend {attendu} "
                f"(point manquant ou en trop avant cette image)")
    while k < len(pts):
        marquer(pts[k])
        k += 1

    d = moteur.resume()
    d.alertes = alertes + d.alertes
    d.points_indetermines = []        # plus de notion d'« indéterminé » : on suit separation.py
    return d


# ===================================================================================== contrôles
def verifier_coherence(d, regles=None, id_a="A", id_b="B"):
    """Rejoue les points dans un moteur neuf et compare. Retourne la liste des incohérences (vide = OK)."""
    pb = []
    m = MoteurScore(d.serveur_initial, regles, id_a, id_b)
    inv = {id_a: "A", id_b: "B"}
    for p in d.points:
        m.point(inv[p["winner_id"]], p["reason"], p["frame_index"])
    r = m.resume()
    if r.sets != d.sets:
        pb.append(f"sets rejoués ≠ sets fournis : {r.sets} vs {d.sets}")
    if r.jeux != d.jeux:
        pb.append("jeux rejoués ≠ jeux fournis")
    if r.points != d.points:
        pb.append("points rejoués ≠ points fournis (scores affichés)")
    if (r.winner_id, r.status) != (d.winner_id, d.status):
        pb.append("vainqueur / statut incohérents")
    for j in d.jeux:                                        # un jeu = tous ses points
        n = sum(1 for p in d.points if (p["set_number"], p["game_number"]) == (j["set_number"], j["game_number"]))
        if n != j["player_a_points"] + j["player_b_points"]:
            pb.append(f"jeu {j['set_number']}.{j['game_number']} : {n} points listés pour "
                      f"{j['player_a_points'] + j['player_b_points']} points comptés")
    for s in d.sets:
        gagnes = [j for j in d.jeux if j["set_number"] == s["set_number"] and j["winner_id"] is not None]
        ga = sum(1 for j in gagnes if j["winner_id"] == id_a)
        gb = sum(1 for j in gagnes if j["winner_id"] == id_b)
        if (ga, gb) != (s["player_a_games"], s["player_b_games"]):
            pb.append(f"set {s['set_number']} : {ga}-{gb} jeux listés ≠ {s['player_a_games']}-{s['player_b_games']}")
    return pb


def afficher_donnees(d):
    print(f"\nSCORE : statut={d.status}  vainqueur={d.winner_id}  serveur initial={d.serveur_initial}")
    for s in d.sets:
        print(f"  set {s['set_number']} : {s['player_a_games']}-{s['player_b_games']}")
    for j in d.jeux:
        tb = " (jeu décisif)" if j["is_tie_break"] else ""
        print(f"  set {j['set_number']} jeu {j['game_number']:2d}{tb:14s} serveur {j['server_id']} : "
              f"{j['player_a_points']}-{j['player_b_points']} ({j['final_score_a']}-{j['final_score_b']}) "
              f"-> {j['winner_id']}")
    print(f"\nPOINTS ({len(d.points)}) :")
    for p in d.points:
        print(f"  {p['set_number']}.{p['game_number']}.{p['point_number']}  image {p['frame_index']!s:>6}  "
              f"{p['winner_id']}  {p['score_a']:>2}-{p['score_b']:<2}  {p['reason']}")
    if d.alertes:
        print(f"\nALERTES ({len(d.alertes)}) :")
        for a in d.alertes:
            print(f"  - {a}")