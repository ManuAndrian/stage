"""
Classe Joueur : la trajectoire d'UN joueur (A ou B) sur un extrait de vidéo.

Un Joueur est construit à partir de joueurs.csv (produit par joueurs.py). Il sait dire où il est à une image
donnée (pieds en mètres, boîte en pixels), à quelle distance il est d'un point (frappe ou rebond ?), quelle
part de l'extrait il couvre et si ses déplacements sont plausibles.

Numérotation : `frame` = numéro d'image du CSV de la balle (colonne frame_csv de joueurs.csv).
"""
import numpy as np
import pandas as pd

try:
    from .court import Y_FILET
except ImportError:
    from court import Y_FILET

COLONNES = {"frame_csv", "x_m", "y_m"}

class Joueur:
    def __init__(self, etiquette, df, nom=None):
        manquantes = COLONNES - set(df.columns)
        if manquantes:
            raise ValueError(f"Colonnes manquantes : {sorted(manquantes)}")
        self.etiquette = etiquette            # "A" ou "B"
        self.nom = nom                        # nom du joueur sur la fiche du match (optionnel)
        self.df = df.sort_values("frame_csv").reset_index(drop=True).copy()
        self._index = {int(f): i for i, f in enumerate(self.df.frame_csv)}


    # ---- création ---------------------------------------------------------------
    @classmethod
    def depuis_csv(cls, chemin, etiquette, nom=None):
        d = pd.read_csv(chemin)
        if "joueur" not in d.columns:
            raise ValueError("joueurs.csv sans colonne 'joueur'.")
        return cls(etiquette, d[d.joueur == etiquette], nom)

    @classmethod
    def paire_depuis_csv(cls, chemin, noms=None):
        """{"A": Joueur, "B": Joueur} ; noms = {"A": "...", "B": "..."} (optionnel)."""
        noms = noms or {}
        return {e: cls.depuis_csv(chemin, e, noms.get(e)) for e in ("A", "B")}

    def __len__(self):
        return len(self.df)

    def __repr__(self):
        nom = f" ({self.nom})" if self.nom else ""
        return f"Joueur {self.etiquette}{nom} : {len(self)} images"

    # ---- accès --------------------------------------------------------------------
    @property
    def frames(self):
        return self.df.frame_csv.values.astype(int)

    def _ligne(self, frame, fenetre=0):
        """Ligne la plus proche dans le temps (à ± fenetre images), ou None."""
        frame = int(frame)
        for ecart in range(0, fenetre + 1):
            for f in (frame - ecart, frame + ecart):
                if f in self._index:
                    return self.df.iloc[self._index[f]]
        return None

    def est_visible(self, frame, fenetre=0):
        return self._ligne(frame, fenetre) is not None

    def position_m(self, frame, fenetre=0):
        """(x, y) des pieds en mètres sur le plan du court, ou None."""
        r = self._ligne(frame, fenetre)
        return None if r is None else (float(r.x_m), float(r.y_m))

    def boite(self, frame, fenetre=0):
        """(x1, y1, x2, y2) en pixels, ou None (aussi None si le CSV n'a pas les boîtes)."""
        r = self._ligne(frame, fenetre)
        if r is None or "x1" not in self.df.columns:
            return None
        return (float(r.x1), float(r.y1), float(r.x2), float(r.y2))

    def hauteur(self, frame, fenetre=0):
        b = self.boite(frame, fenetre)
        return None if b is None else b[3] - b[1]

    # ---- mesures --------------------------------------------------------------------
    
    def distance_a(self, pos_m, frame, fenetre=2):
        """Plus petite distance (m) entre les pieds du joueur et pos_m, sur frame ± fenetre. None si absent."""
        meilleure = None
        for f in range(int(frame) - fenetre, int(frame) + fenetre + 1):
            p = self.position_m(f)
            if p is None:
                continue
            d = float(np.hypot(p[0] - pos_m[0], p[1] - pos_m[1]))
            meilleure = d if meilleure is None else min(meilleure, d)
        return meilleure

    def couverture(self, debut, fin, pas=1):
        """Part des images range(debut, fin, pas) où le joueur est présent."""
        attendues = list(range(int(debut), int(fin), int(pas)))
        if not attendues:
            return 0.0
        return sum(1 for f in attendues if f in self._index) / len(attendues)

    def pas_max_m(self, ecart_images=2):
        """Plus grand déplacement (m) entre deux images analysées consécutives (ecart_images = pas de l'analyse).
        Une valeur > 1,5 m signale souvent une personne confondue avec le joueur."""
        s = self.df
        if len(s) < 2:
            return 0.0
        ecart = s.frame_csv.diff().values[1:]
        pas = np.hypot(np.diff(s.x_m.values), np.diff(s.y_m.values))
        pas = pas[ecart == ecart_images]
        return float(pas.max()) if len(pas) else 0.0

    def hauteur_mediane(self):
        if "y1" not in self.df.columns:
            return None
        return float((self.df.y2 - self.df.y1).median())

    def cote_dominant(self):
        """"proche" ou "lointain" selon la position médiane du joueur."""
        return "proche" if float(self.df.y_m.median()) >= Y_FILET else "lointain"

    def resume(self):
        return {"etiquette": self.etiquette, "images": len(self), "cote": self.cote_dominant() if len(self) else None,
                "pas_max_m": round(self.pas_max_m(), 2), "hauteur_mediane_px": self.hauteur_mediane()}