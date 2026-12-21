"""Chemins et imports partagés pour les scripts d'analyse.

Ajoute la racine du projet et le dossier models/ à sys.path, puis
réexporte les classes utilitaires (Court, Balle, Joueur...).
"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
MODELS = RACINE / "models"
ANALYSE = Path(__file__).resolve().parent

for p in (str(RACINE), str(MODELS), str(ANALYSE),
          str(ANALYSE / "service_echange"), str(ANALYSE / "Joueur"),
          str(ANALYSE / "balle"), str(ANALYSE / "scoring")):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.court import Court, COULOIR, LARGEUR_DOUBLE, Y_FILET, Y_SERVICE
from models.balle import Balle
from models.joueur import Joueur, SuiviJoueurs
