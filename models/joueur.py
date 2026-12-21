import numpy as np
import pandas as pd

try:
    from .court import Y_FILET
except ImportError:
    from court import Y_FILET


class Joueur:
    """Représente un joueur suivi (ex. A ou B) et ses positions au fil des frames."""

    def __init__(self, nom: str, df_positions: pd.DataFrame, camp: str | None = None):
        self.nom = str(nom)
        self.df = df_positions.sort_values("frame_csv").reset_index(drop=True).copy()
        if not self.df.empty:
            self.df["cx_px"] = (self.df["x1"].astype(float) + self.df["x2"].astype(float)) / 2.0
            self.df["cy_px"] = (self.df["y1"].astype(float) + self.df["y2"].astype(float)) / 2.0
        self.camp = camp or self._deduire_camp()

    def _deduire_camp(self) -> str | None:
        if self.df.empty or "y_m" not in self.df.columns:
            return None
        return "proche" if float(self.df["y_m"].median()) >= Y_FILET else "lointain"

    def position_a(self, frame: float, tol: int = 6) -> dict | None:
        """Retourne la détection la plus proche de `frame` dans `±tol` frames."""
        if self.df.empty:
            return None
        sub = self.df[(self.df["frame_csv"] - frame).abs() <= tol].copy()
        if sub.empty:
            return None
        sub["ecart"] = (sub["frame_csv"] - frame).abs()
        row = sub.sort_values("ecart").iloc[0]
        return {
            "joueur": self.nom,
            "camp": self.camp,
            "frame_csv": int(row["frame_csv"]),
            "x_m": float(row["x_m"]),
            "y_m": float(row["y_m"]),
            "cx_px": float(row["cx_px"]),
            "cy_px": float(row["cy_px"]),
            "x1": float(row["x1"]),
            "y1": float(row["y1"]),
            "x2": float(row["x2"]),
            "y2": float(row["y2"]),
        }

    def distance_balle_px(self, frame: float, x_px: float, y_px: float, tol: int = 6) -> float | None:
        """Distance en pixels entre le centre/corps détecté du joueur et la balle à `frame`."""
        pos = self.position_a(frame, tol=tol)
        if pos is None:
            return None
        return float(np.hypot(pos["cx_px"] - x_px, pos["cy_px"] - y_px))

    def est_en_fond_de_court(
        self,
        frame: float,
        ym_proche_min: float = 21.5,
        ym_lointain_max: float = 2.2,
        tol: int = 6,
    ) -> bool:
        pos = self.position_a(frame, tol=tol)
        if pos is None:
            return False
        if self.camp == "proche":
            return pos["y_m"] >= ym_proche_min
        if self.camp == "lointain":
            return pos["y_m"] <= ym_lointain_max
        return False


class SuiviJoueurs:
    """Charge `joueurs.csv` et donne accès aux objets `Joueur`."""

    def __init__(self, joueurs: list[Joueur]):
        self.joueurs = joueurs
        self.par_nom = {j.nom: j for j in joueurs}

    @classmethod
    def depuis_csv(cls, chemin_csv: str) -> "SuiviJoueurs":
        df = pd.read_csv(chemin_csv)
        if df.empty:
            return cls([])
        liste = [Joueur(nom, grp) for nom, grp in df.groupby("joueur")]
        return cls(liste)

    def par_camp(self, camp: str) -> Joueur | None:
        for j in self.joueurs:
            if j.camp == camp:
                return j
        return None

    def serveur_probable(self, frame_toss: float, x_px: float, y_px: float, camp: str | None = None, tol: int = 6):
        candidats = [j for j in self.joueurs if camp is None or j.camp == camp] or self.joueurs
        meilleur = None
        for j in candidats:
            pos = j.position_a(frame_toss, tol=tol)
            if pos is None:
                continue
            dist = float(np.hypot(pos["cx_px"] - x_px, pos["cy_px"] - y_px))
            if meilleur is None or dist < meilleur[0]:
                meilleur = (dist, j, pos)
        return meilleur[1:] if meilleur else (None, None)