"""
Étape 1 de la séparation rebonds / frappes : des MESURES, aucune décision.

Petites fonctions indépendantes :
  cote(y_px, y_split)                      -> "proche" | "lointain"
  caracteristiques(evt, precedent, fps)    -> dict de mesures d'un événement
  etiquettes_par_sequence(evts, y_split)   -> étiquettes PROVISOIRES par la structure de l'échange
  resume_par_groupe(lignes)                -> médiane / min / max d'une mesure par étiquette

Les vitesses sont converties en px/SECONDE (fps pris en compte) pour pouvoir comparer
des vidéos à 30 et à 50 images par seconde.

ÉTIQUETTES PROVISOIRES : elles viennent de la seule structure de l'échange, jamais des
mesures (sinon on tournerait en rond). Hypothèse : un rebond côté proche est suivi de la
frappe du joueur proche, avant le rebond côté lointain. Donc dans une suite d'événements
côté proche consécutifs, le premier est un rebond et le suivant une frappe. Fausse si un
rebond a été manqué, ou s'il y a une volée : à vérifier dans la vidéo.

Usage (PowerShell) :
  python evenements.py --csv test30\\video7_ball_1.csv --fps 30 --cache 10
"""
import argparse
import math

import numpy as np

from balle import Balle


def cote(y_px, y_split=520.0):
    """"proche" (côté caméra) si le point est sous la ligne y_split de l'image."""
    return "proche" if y_px >= y_split else "lointain"


def _fini(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def caracteristiques(evt, precedent, fps, y_split=520.0):
    """Mesures d'un événement détecté par Balle.detecter_rebonds. precedent = l'événement
    d'avant (ou None). Rien n'est décidé ici."""
    vy_av, vy_ap = evt["vy_avant"] * fps, evt["vy_apres"] * fps
    vx_av, vx_ap = evt["vx_avant"] * fps, evt["vx_apres"] * fps
    ap_connu = _fini(vy_ap) and _fini(vx_ap)
    v_av = math.hypot(vx_av, vy_av)
    v_ap = math.hypot(vx_ap, vy_ap) if ap_connu else float("nan")
    return {
        "image": evt["frame"],
        "temps_s": evt["frame"] / fps,
        "cote": cote(evt["y"], y_split),
        "cache": bool(evt["cache"]),
        "y_max": bool(evt["y_max"]),
        "vy_avant": vy_av,
        "vy_apres": vy_ap if _fini(vy_ap) else float("nan"),
        "ratio_vy": (vy_ap / vy_av) if _fini(vy_ap) and abs(vy_av) > 30 else float("nan"),
        "ratio_v": (v_ap / v_av) if ap_connu and v_av > 30 else float("nan"),
        "ratio_vx": (vx_ap / vx_av) if _fini(vx_ap) and abs(vx_av) > 30 else float("nan"),
        "inversion_vx": bool(_fini(vx_ap) and vx_av * vx_ap < 0),
        "delai_prec_s": ((evt["frame"] - precedent["frame"]) / fps) if precedent else float("nan"),
        "z": evt["z"],
    }


def etiquettes_par_sequence(evts, y_split=520.0):
    """Étiquettes PROVISOIRES : "rebond", "frappe" ou "?" pour chaque événement (même ordre).
    Voir l'hypothèse dans l'en-tête du fichier."""
    evts_ord = sorted(range(len(evts)), key=lambda i: evts[i]["frame"])
    lab = ["?"] * len(evts)
    cotes = [cote(evts[i]["y"], y_split) for i in evts_ord]
    k = 0
    while k < len(evts_ord):
        j = k
        while j + 1 < len(evts_ord) and cotes[j + 1] == cotes[k]:
            j += 1
        suite = evts_ord[k:j + 1]                    # événements consécutifs du même côté
        if cotes[k] == "lointain":
            for i in suite:
                lab[i] = "rebond"                    # on ne détecte pas les frappes lointaines
        elif len(suite) == 1:
            lab[suite[0]] = "rebond"
        elif len(suite) == 2:
            lab[suite[0]], lab[suite[1]] = "rebond", "frappe"
        else:                                        # 3 ou plus : trop ambigu
            lab[suite[0]] = "rebond"
        k = j + 1
    return lab


def resume_par_groupe(lignes, mesure):
    """{étiquette: (n, médiane, min, max)} d'une mesure, en ignorant les valeurs inconnues."""
    out = {}
    for lab in sorted({l["etiquette"] for l in lignes}):
        v = [l[mesure] for l in lignes if l["etiquette"] == lab and _fini(l[mesure])]
        out[lab] = (len(v), float(np.median(v)), min(v), max(v)) if v else (0, float("nan"), float("nan"), float("nan"))
    return out


def tableau(csv_path, fps, cache=10, y_split=520.0):
    balle = Balle.from_csv(csv_path, fps=fps)
    # continuite_x=False : on garde TOUS les événements, y compris ceux qui ressemblent à des frappes
    evts = sorted(balle.detecter_rebonds(cache=cache, min_z=4, continuite_x=False),
                  key=lambda e: e["frame"])
    etiq = etiquettes_par_sequence(evts, y_split)
    lignes, prec = [], None
    for e, lab in zip(evts, etiq):
        c = caracteristiques(e, prec, fps, y_split)
        c["etiquette"] = lab
        lignes.append(c)
        prec = e
    return lignes


def _f(v, fmt):
    return "   -  " if not _fini(v) else format(v, fmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--cache", type=int, default=10)
    ap.add_argument("--y-split", type=float, default=520.0,
                    help="ligne de l'image séparant côté lointain (au-dessus) et proche (en dessous)")
    args = ap.parse_args()

    lignes = tableau(args.csv, args.fps, args.cache, args.y_split)
    print(f"{len(lignes)} événements (fps={args.fps:g}, y_split={args.y_split:g}) ; vitesses en px/s\n")
    print(f"{'image':>7} {'t(s)':>6} {'côté':>8} {'caché':>5} {'ymax':>4} {'vy_av':>7} {'vy_ap':>7} "
          f"{'r_vy':>6} {'r_v':>6} {'r_vx':>6} {'inv_x':>5} {'délai':>6}  étiquette provisoire")
    for l in lignes:
        print(f"{l['image']:7.1f} {l['temps_s']:6.2f} {l['cote']:>8} {'oui' if l['cache'] else '-':>5} "
              f"{'oui' if l['y_max'] else '-':>4} {_f(l['vy_avant'], '7.0f')} {_f(l['vy_apres'], '7.0f')} "
              f"{_f(l['ratio_vy'], '6.2f')} {_f(l['ratio_v'], '6.2f')} {_f(l['ratio_vx'], '6.2f')} "
              f"{'oui' if l['inversion_vx'] else '-':>5} {_f(l['delai_prec_s'], '6.2f')}  {l['etiquette']}")

    proches = [l for l in lignes if l["cote"] == "proche"]
    print("\nCôté PROCHE seulement : médiane [min, max] par étiquette provisoire")
    for mesure in ("vy_apres", "ratio_vy", "ratio_v", "ratio_vx", "delai_prec_s"):
        r = resume_par_groupe(proches, mesure)
        txt = " | ".join(f"{lab} (n={n}) : {med:.2f} [{lo:.2f}, {hi:.2f}]" for lab, (n, med, lo, hi) in r.items())
        print(f"  {mesure:>13} : {txt}")


if __name__ == "__main__":
    main()