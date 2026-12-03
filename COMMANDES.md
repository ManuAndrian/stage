# Commandes du projet (depuis `WASB-SBDT`, PowerShell)

> Toutes les commandes se lancent depuis le dossier `WASB-SBDT`.
> En PowerShell, pas de `^` pour continuer une ligne : tout sur une seule ligne
> (ou backtick `` ` `` en fin de ligne).

## 1. Détection de la balle (réseau WASB)

```powershell
python run_video_thr05.py --repo . --weights pretrained_weigths\wasb_tennis_best.pth.tar --video video7.mp4 --out test30 --start 0 --max-frames 700 --max-disp 700 --device cpu
```

- `--video` : la vidéo à analyser
- `--out` : dossier de sortie → `<out>\<video>_ball.csv` et `<video>_overlay.mp4`
- `--start` / `--max-frames` : plage d'images (0 = toute la vidéo)
- `--roi x0,y0,x1,y1` : zone à analyser en pixels (ex. `--roi 120,50,1130,700`)
- `--inp-width` : largeur d'entrée réseau (ex. 896)
- `--max-disp` : déplacement max entre deux frames en px (défaut 300)
- `--device cpu` ou `--device cuda`
- `run_video_thr05.py` a `SCORE_THRESHOLD = 0.5` ; `run_video.py` a `0.25`

Sortie : CSV `frame,x,y,visible,score` par frame.

## 2. Conversion vidéo 30 fps (ffmpeg)

```powershell
$ff = "C:\Users\Andriantsoa\AppData\Roaming\Python\Python313\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe"
& $ff -y -i video7.mp4 -vf fps=30 -an -c:v libx264 -crf 14 -preset slow video7_30fps.mp4
```

## 3. Nettoyage / interpolation du CSV de balle

```powershell
python ball_clean.py --csv test30\video7_ball.csv --video video7.mp4 --out-csv test30\video7_ball_clean.csv --out-video test30\test_overlay.mp4 --start-frame 0 --end-frame 700 --max-gap 7 --max-speed 55
```

- `--max-gap` : frames max interpolées entre 2 détections (défaut 7)
- `--max-speed` : vitesse max en px/frame (défaut 55)
- `--min-isolated-score` : score min pour garder une détection isolée (défaut 1.5)
- Colonne `source` dans le CSV : `raw`, `interp`, `rejected`, `none`

## 4. Calibration du court (homographie pixels -> mètres)

```powershell
python models\court.py video7.mp4
```

- Argument **positionnel** (pas de `--video`)
- Cliquer les 4 coins dans l'ordre : 1 lointain GAUCHE, 2 lointain DROIT, 3 proche DROIT, 4 proche GAUCHE
- Puis touche `q` → crée `court.json` et `verification_court.jpg`

## 5. Rebonds sur vidéo (overlay de contrôle)

```powershell
python models\test_rebond.py --csv test30\video7_ball_clean.csv --video video7.mp4 --ralenti 3 --out test30\rebonds_test.mp4 --court court.json --continuite-x
```

- `--csv` : CSV de balle (brut ou `_clean`)
- `--video` : vidéo source pour l'overlay
- `--out` : fichier mp4 de sortie
- `--court court.json` : affiche position en mètres + dedans/dehors
- `--continuite_x` : exige la continuité du mouvement latéral (filtre les frappes)
- `--cache N` : détection des rebonds cachés (trou max en images)
- `--min-saut`, `--min-z`, `--fenetre` : seuils de détection
- `--avec-interp` : inclure les points interpolés (déconseillé)
- `--debut` / `--fin` : plage d'images de la vidéo de sortie
- `--ralenti N` : chaque image répétée N fois

## 6. Événements (rebond vs frappe, mesures)

```powershell
python models\evenement.py --csv test30\video7_ball.csv --fps 30 --cache 10
```

- `--fps` **obligatoire** : 30 pour les vidéos converties, 50 pour les anciennes
- `--y-split` : ligne image séparant côté lointain/proche (défaut 520)
- Affiche mesures (vitesses px/s, ratios) + résumé médianes par côté

## 7. Séparation rebonds/frappes + fautes (double rebond)

```powershell
python models\separation.py --csv test30\video7_ball.csv --fps 30 --cache 10 --court court.json
```

- `--court court.json` : verdict dedans/dehors/limite en mètres
- `--double` : limites du **double** (défaut : simple)
- `--marge` : marge en mètres pour le verdict "limite" (défaut 0.25)
- Détecte les doubles rebonds (faute au 2e rebond) et les rebonds secondaires sans frappe

## 8. Vérification de la cadence vidéo

```powershell
python verif_cadence.py video7.mp4 --debut 200 --n 600
```

- `--debut` : frame de départ, `--n` : nombre d'images analysées
- Détecte les images dupliquées (cadence réelle vs annoncée)

## 9. Diagnostic des seuils de détection (heatmap)

```powershell
python annotate_ball\diagnostic_seuils.py --repo . --weights pretrained_weigths\wasb_tennis_best.pth.tar --video video7.mp4 --gt annotate_ball\gt_video7.csv --roi 120,50,1130,700 --inp-width 896 --out diag_896
```

- `--gt` : CSV de ground truth (annotation manuelle)
- `--roi`, `--inp-width` : mêmes réglages que `run_video_thr05.py`
- `--out` : préfixe des fichiers `*_pic_heatmap.csv` et `*_seuils.csv`
- `--y-split` : séparation loin/proche pour les stats

## 10. Annotation manuelle (ground truth)

```powershell
python annotate_ball\annotate_ball.py --video video7.mp4 --start 150 --end 260 --out annotate_ball\gt_video7.csv --roi 150,50,1100,700 --scale 1.5
```

- `--out` : CSV de vérité terrain (reprise si le fichier existe)
- `--roi x0,y0,x1,y1`, `--scale` : zoom d'affichage

## 11. Comparaison prédictions vs ground truth

```powershell
python annotate_ball\compare_ball.py --gt annotate_ball\gt_video7.csv --pred brut025=test30\video7_ball.csv nettoye=test30\video7_ball_clean.csv --tol 10 --y-split 360
```

- `--pred nom=chemin.csv` : une entrée par prédiction à comparer
- `--tol` : tolérance en pixels, `--y-split` : séparation zones
- Sortie : `comparaison.csv`

## 12. Joueurs

`models\joueur.py` est une **classe** (pas un script) : elle lit `joueurs.csv`
(colonnes `frame_csv`, `joueur` = "A"/"B", `x_m`, `y_m`, `x1,y1,x2,y2`).
Le script de détection des joueurs (YOLO -> `joueurs.csv`) n'existe pas encore.

## Arborescence type

```
WASB-SBDT/
├── video7.mp4, video7_30fps.mp4, double_f1.mp4, faute.mp4
├── court.json, verification_court.jpg
├── pretrained_weigths\wasb_tennis_best.pth.tar
├── run_video.py, run_video_thr05.py, ball_clean.py, verif_cadence.py
├── models\  (balle.py, joueur.py, court.py, test_rebond.py, evenement.py, separation.py)
├── annotate_ball\  (annotate_ball.py, compare_ball.py, diagnostic_seuils.py)
├── test30\        (CSV + overlays de la vidéo 30 fps)
├── test\          (CSV de double_faute / double_f1)
└── test_full_hi_thr05\
```
