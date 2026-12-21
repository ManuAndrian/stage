# Script v1 — Pipeline complet : vidéo → score → base de données

Toutes les commandes se lancent depuis la racine `WASB-SBDT/` avec le venv :

```powershell
$PY = ".venv\Scripts\python.exe"
```

Remplacer `XXX` par le nom de la vidéo (ex. `mp3`, `idj1`).

---

## Étape 0 — Prérequis (une seule fois par vidéo)

### 0a. `court.json` — homographie de LA vidéo

Si pas encore fait pour cette vidéo (les coins dépendent de la caméra) :

```powershell
.venv\Scripts\python.exe models\court.py video_test\XXX.mp4
# cliquer les 4 coins dans l'ordre : 1 lointain GAUCHE, 2 lointain DROIT,
# 3 proche DROIT, 4 proche GAUCHE  ->  touche Q pour valider
# produit : court.json + verification_court.jpg (à la racine)
```

### 0b. Détection de la balle → `XXX_ball.csv`

```powershell
.venv\Scripts\python.exe run_video.py --repo . --video video_test\XXX.mp4 --out test --device cpu
# produit : test\XXX_ball.csv  (+ test\XXX_overlay.mp4)
# --device cuda si carte NVIDIA dispo
```

### 0c. Détection des joueurs → `XXX_joueurs.csv`

```powershell
.venv\Scripts\python.exe analyse\Joueur\detect_joueur.py video_test\XXX.mp4 test\XXX_joueurs.csv test\XXX_annote.mp4 court.json
# args positionnels : video, csv joueurs, vidéo annotée, court.json
```

### 0d. Identité des joueurs (changements de camp) → `identite_XXX.json`

```powershell
.venv\Scripts\python.exe analyse\Joueur\id_joueur.py --video video_test\XXX.mp4 --joueurs test\XXX_joueurs.csv --fps 30 --proche-initial A --sortie test\identite_XXX.json
```

Convention : la personne `"A"` de l'identité = `player_a_id` en base
(celle qui était côté proche au début, avec `--proche-initial A`).

---

## Étape 1 — Test du score SANS base (à faire en premier)

Vérifie toute la chaîne : séparation → services → extraction_score → affichage.

```powershell
.venv\Scripts\python.exe analyse\test_vers_base.py --csv test\XXX_ball.csv --players-csv test\XXX_joueurs.csv --court court.json --identite test\identite_XXX.json --fps 30
```

Options utiles :
- `--double` si match en double
- `--video video_test\XXX.mp4` pour la validation visuelle des événements
- `--sans-validation-joueurs` pour désactiver la validation par boîtes

**Contrôler la sortie** : nombre d'événements/services, score affiché
(sets/jeux/points), `Cohérence : OK`, alertes et points indéterminés.
Si le score est plausible → passer à l'étape 2.

---

## Étape 2 — Insertion en base

### 2a. Première fois : créer les joueurs par leur nom

```powershell
.venv\Scripts\python.exe analyse\test_vers_base.py --csv test\XXX_ball.csv --players-csv test\XXX_joueurs.csv --court court.json --identite test\identite_XXX.json --fps 30 --vers-base --nom-a "Prenom Nom A" --nom-b "Prenom Nom B"
```

Le script crée les 2 joueurs dans `t_joueur`, puis insère
match → sets → jeux → historique des points.
À la fin : `Match inséré : t_match.id = X`.

### 2b. Runs suivants : réutiliser les ids (évite les doublons de joueurs)

```powershell
.venv\Scripts\python.exe analyse\test_vers_base.py --csv test\XXX_ball.csv --players-csv test\XXX_joueurs.csv --court court.json --identite test\identite_XXX.json --fps 30 --vers-base --id-a <ID_A> --id-b <ID_B>
```

⚠️ `--nom-a/--nom-b` crée de NOUVEAUX joueurs à chaque run — ne pas rejouer
avec les noms après le premier test.

---

## Étape 3 — Vérification en base

```sql
-- dans tennis_db (voir bdd/conn/.env)
SELECT id, nom, prenom FROM t_joueur ORDER BY id;
SELECT * FROM t_match ORDER BY id DESC LIMIT 5;
SELECT * FROM t_sets  WHERE match_id = <ID_MATCH>;
SELECT * FROM t_jeux  WHERE match_id = <ID_MATCH> ORDER BY set_number, game_number;
SELECT point_number, winner_id, score_a, score_b, reason, frame_index
FROM t_historique_points WHERE match_id = <ID_MATCH> ORDER BY id;
```
---

## Debug / contrôle intermédiaire

```powershell
# Séparation + services seuls (tableau des événements, pas de score BDD)
.venv\Scripts\python.exe analyse\test_separation.py --csv test\XXX_ball.csv --fps 30 --court court.json --players-csv test\XXX_joueurs.csv

# Annotation vidéo des échanges (rebonds/frappes sur l'image)
.venv\Scripts\python.exe analyse\annoter_echanges.py --video video_test\XXX.mp4 --csv test\XXX_ball.csv --players-csv test\XXX_joueurs.csv --court court.json --fps 30 --out test\XXX_echanges.mp4
```

## Dépannage rapide

| Symptôme | Cause probable |
|---|---|
| `ModuleNotFoundError` | lancer avec `.venv\Scripts\python.exe`, pas `python` système |
| Pas de services détectés | services manqués → points invisibles pour extraction_score ; vérifier `test_separation.py` |
| `points_indetermines` nombreux | échanges sans preuve claire (faute sans frappe adverse, etc.) — normal sur vidéo difficile |
| Écart avec le score réel | comparer `afficher_score` (match.py, permissif) vs `afficher_donnees` (extraction_score, strict) ; les services manqués expliquent l'écart |
| FK violation à l'insertion | `--id-a/--id-b` doivent exister dans `t_joueur` |
