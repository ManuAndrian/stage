"""Point d'entrée de test pour separation.py.

Délègue à separation.main() : même CLI (--csv, --fps, --court,
--players-csv, --double, --marge...), mêmes sorties (tableau des
événements + services + score).

  python analyse/test_separation.py --csv test_lo/mp3_ball.csv --fps 30 ^
      --court court.json --players-csv test_lo/mp3_joueurs.csv
"""
import sys
from pathlib import Path

ANALYSE = Path(__file__).resolve().parent
if str(ANALYSE) not in sys.path:
    sys.path.insert(0, str(ANALYSE))

import chemins  # noqa: F401  (ajoute models/, la racine et les sous-dossiers à sys.path)

from separation import main


if __name__ == "__main__":
    main()
