"""
Test visuel de la détection de rebonds, sans aucune annotation.

Lit le CSV de WASB (ou le CSV nettoyé), détecte les rebonds avec balle.py, les
affiche dans le terminal et écrit une vidéo où chaque rebond est marqué.

Mettez balle.py (et court.py si vous voulez les mètres) dans le même dossier.

Exemples (PowerShell) :
  python test_rebond.py --csv test_full_hi_thr05\\video7_ball.csv --video video7.mp4
  python test_rebond.py --csv video7_ball_clean.csv --video video7.mp4 --ralenti 3
  python test_rebond.py --csv ...\\video7_ball.csv --video video7.mp4 --court court.json

Utilisez la vidéo ORIGINALE (pas le _overlay.mp4 : sa traînée jaune gênerait).
Sortie : rebonds_overlay.mp4 (cercle orange = rebond, violet = rebond CACHÉ estimé ; "y max" = maximum de y aussi visible)
"""
import argparse
import sys

import cv2
import numpy as np

from balle import Balle

ORANGE = (0, 165, 255)   # BGR : rebond
BLEU = (255, 120, 0)     # BGR : frappe probable
VERT = (0, 220, 0)       # détections de balle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="rebonds_overlay.mp4")
    ap.add_argument("--fps", type=float, default=None, help="par défaut : celle de la vidéo")
    ap.add_argument("--min-saut", type=float, default=2.0,
                    help="saut de vitesse verticale minimal (px/image) ; baissez-le si rien n'est trouvé")
    ap.add_argument("--fenetre", type=int, default=4)
    ap.add_argument("--min-z", type=float, default=4.0,
                    help="le saut doit valoir au moins N fois son incertitude (2 = permissif, 6 = strict)")
    ap.add_argument("--cache", type=int, default=16,
                    help="rebonds cachés (balle masquée par un joueur...) : trou maximal en images "
                         "dans lequel on estime un rebond ; 0 = désactivé")
    ap.add_argument("--continuite-x", action="store_true",
                    help="écarte les événements où le mouvement latéral change de sens ou de vitesse "
                         "(typique d'une frappe)")
    ap.add_argument("--marge-court", type=float, default=1.5,
                    help="avec --court : un rebond à plus de N mètres hors du court est écarté")
    ap.add_argument("--avec-interp", action="store_true",
                    help="garder aussi les points interpolés (déconseillé)")
    ap.add_argument("--debut", type=int, default=None, help="première image de la vidéo de sortie")
    ap.add_argument("--fin", type=int, default=None, help="dernière image de la vidéo de sortie")
    ap.add_argument("--ralenti", type=int, default=1,
                    help="chaque image est répétée N fois (3 = 3 fois plus lent)")
    ap.add_argument("--court", default=None, help="court.json : affiche aussi la position en mètres")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir {args.video}")
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    balle = Balle.from_csv(args.csv, fps=fps, avec_interp=args.avec_interp)
    if len(balle.frames) == 0:
        raise SystemExit("Aucune détection de balle dans ce CSV.")
    segs = balle.segments()
    plus_long = max(len(s) for s in segs)
    print(f"Vidéo {W}x{H} @ {fps:.1f} fps | {len(balle.frames)} détections de balle, "
          f"{len(segs)} trajectoires (la plus longue : {plus_long} points)")

    rebonds = balle.detecter_rebonds(fenetre=args.fenetre, min_saut=args.min_saut, min_z=args.min_z,
                                     continuite_x=args.continuite_x, cache=args.cache)

    court = None
    if args.court:
        from court import Court
        court = Court.load(args.court)

    ecartes = []
    if court:
        gardes = []
        for r in rebonds:
            if court.est_dedans([r["x"], r["y"]], simple=False, marge=args.marge_court):
                gardes.append(r)
            else:
                ecartes.append(r)
        rebonds = gardes

    # ---- affichage terminal ----------------------------------------------------
    if not rebonds:
        print("\nAUCUN rebond détecté.")
        sans_cx = []
        if args.continuite_x:
            sans_cx = balle.detecter_rebonds(fenetre=args.fenetre, min_saut=args.min_saut,
                                             min_z=args.min_z)
        if ecartes:
            print(f"{len(ecartes)} événement(s) écarté(s) car hors du court "
                  f"(image {', '.join(f'{r['frame']:.0f}' for r in ecartes)}).")
        elif sans_cx:
            print(f"{len(sans_cx)} événement(s) écarté(s) par --continuite-x "
                  f"(image {', '.join(f'{r['frame']:.0f}' for r in sans_cx)}) : "
                  "retirez l'option pour les voir.")
        else:
            tous = balle.detecter_rebonds(fenetre=args.fenetre, min_saut=-1e9, min_z=-1e9)
            if tous:
                best = max(c["saut"] for c in tous)
                print(f"Plus grand saut de vitesse trouvé : {best:.2f} px/image "
                      f"(seuil actuel : {args.min_saut}). Essayez --min-saut {max(best*0.8, 0.3):.1f} "
                      f"ou --min-z 2")
            else:
                print("Les trajectoires sont trop courtes ou trop trouées : il faut au moins "
                      "3 points de chaque côté d'un rebond.")
    else:
        print(f"\n{len(rebonds)} événement(s) détecté(s) :")
        en_tete = f"{'#':>2} {'image':>8} {'y_max':>6} {'cache':>5} {'x':>7} {'y':>7} {'saut':>6} {'z':>5} {'vy_av':>6} {'vy_ap':>6} {'vx_av':>6} {'vx_ap':>6}"
        if court:
            en_tete += f" {'X(m)':>6} {'Y(m)':>6}  dedans?"
        print(en_tete)
        for k, r in enumerate(rebonds, 1):
            ligne = (f"{k:>2} {r['frame']:>8.2f} {('oui' if r['y_max'] else 'non'):>6} {('oui' if r['cache'] else '-'):>5} {r['x']:>7.1f} {r['y']:>7.1f} "
                     f"{r['saut']:>6.1f} {r['z']:>5.1f} {r['vy_avant']:>6.1f} {r['vy_apres']:>6.1f} {r['vx_avant']:>6.1f} {r['vx_apres']:>6.1f}")
            if court:
                X, Y = court.pixel_to_court([r["x"], r["y"]])[0]
                ligne += f" {X:>6.2f} {Y:>6.2f}"
                ligne += "  " + ("dedans" if court.est_dedans([r["x"], r["y"]]) else "DEHORS")
            print(ligne)
        for k, r in enumerate(rebonds, 1):
            if r.get("plage"):
                print(f"   -> #{k} : rebond caché, instant estimé entre les images "
                      f"{r['plage'][0]:.1f} et {r['plage'][1]:.1f} (balle invisible à cet endroit)")

    if ecartes:
        print(f"\nÉcartés car hors du court (marge {args.marge_court} m) : "
              + ", ".join(f"image {r['frame']:.0f}" for r in ecartes))

    # ---- vidéo de contrôle ------------------------------------------------------
    debut = args.debut if args.debut is not None else max(0, int(balle.frames.min()) - 10)
    fin = args.fin if args.fin is not None else int(balle.frames.max()) + 10
    if total > 0:
        fin = min(fin, total - 1)
    pos = {int(f): (x, y) for f, x, y in zip(balle.frames, balle.x, balle.y)}

    cap.set(cv2.CAP_PROP_POS_FRAMES, debut)
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in range(debut, fin + 1):
        ok, img = cap.read()
        if not ok:
            break
        # traînée des 12 dernières images
        for g in range(max(debut, f - 12), f + 1):
            if g in pos:
                cv2.circle(img, (int(pos[g][0]), int(pos[g][1])), 3 if g < f else 6, VERT, -1 if g < f else 2)
        # marqueurs de rebond : visibles 15 images après l'événement
        for k, r in enumerate(rebonds, 1):
            d = f - round(r["frame"])
            if 0 <= d <= 15:
                col = (255, 0, 255) if r["cache"] else ORANGE
                p = (int(r["x"]), int(r["y"]))
                cv2.circle(img, p, 20, col, 3)
                cv2.putText(img, f"REBOND {k}{' CACHE?' if r['cache'] else ''}{' (y max)' if r['y_max'] else ''}",
                            (p[0] + 24, p[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        n_ok = sum(1 for r in rebonds if round(r["frame"]) <= f)
        cv2.putText(img, f"image {f} | evenements detectes jusqu'ici : {n_ok}/{len(rebonds)}",
                    (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        for _ in range(max(1, args.ralenti)):
            vw.write(img)
    vw.release()
    cap.release()
    print(f"\nVidéo : {args.out} (images {debut} à {fin}). Regardez si les cercles orange "
          f"tombent bien là où la balle touche le sol.")


if __name__ == "__main__":
    main()