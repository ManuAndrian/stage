import argparse
import sys
from pathlib import Path

import pandas as pd

ANALYSE = Path(__file__).resolve().parent
if str(ANALYSE) not in sys.path:
    sys.path.insert(0, str(ANALYSE))

import chemins  # noqa: F401  (ajoute models/ à sys.path)
from court import Court
from filtrer_ball import charger_homographie_court, filtrer_balles
from service import (
    MARGE_DEFAUT_M,
    MAX_FENETRE_REBOND_DEFAUT,
    analyser_services_et_points,
    detecter_services_df_v2,
)


def main():
    parser = argparse.ArgumentParser(description="Test isolé de détection de services  sur CSV balle + joueurs.")
    parser.add_argument("csv_files", nargs="+", help="Chemins vers un ou plusieurs fichiers *_ball.csv")
    parser.add_argument("--players-csv", type=str, required=True, help="Chemin vers le CSV joueurs (*_joueurs.csv) : obligatoire pour la détection")
    parser.add_argument("--hauteur-frame", type=float, default=1080.0, help="Hauteur vidéo en pixels (défaut: 1080)")
    parser.add_argument("--centre-xm", type=float, default=5.485, help="Coordonnée x_m centrale du court")
    parser.add_argument("--centre-px", type=float, default=None, help="Coordonnée x centrale en pixels (optionnel)")
    parser.add_argument("--court", type=str, default=None, help="Chemin vers court.json (active l'évaluation des fautes de service)")
    parser.add_argument("--marge", type=float, default=MARGE_DEFAUT_M, help="Marge en mètres pour le verdict faute")
    parser.add_argument("--max-fenetre-rebond", type=int, default=MAX_FENETRE_REBOND_DEFAUT, help="Images max après l'impact pour trouver le rebond")
    parser.add_argument("--journal", "--journal-v2", dest="journal", action="store_true",
                        help="Affiche aussi les apex rejetés et la raison")
    args = parser.parse_args()

    df_joueurs = pd.read_csv(args.players_csv)
    court = Court.load(args.court) if args.court else None
    if court is None:
        print("ATTENTION : pas de --court, verdicts ok/FAUTE non évalués.")

    for path in args.csv_files:
        df = pd.read_csv(path)
        H_px2m = charger_homographie_court(args.court)
        df = filtrer_balles(df, H_px2m=H_px2m, v_max_px=140.0, max_trou_interp=15)
        journal = [] if args.journal else None
        res = detecter_services_df_v2(
            df,
            df_joueurs,
            hauteur_frame=args.hauteur_frame,
            centre_xm=args.centre_xm,
            centre_px=args.centre_px,
            court=court,
            marge_m=args.marge,
            max_fenetre_rebond=args.max_fenetre_rebond,
            journal=journal,
        )
        if journal:
            print(f"--- Journal ({path}) ---")
            for r in journal:
                print(f"  f{r['frame']:<5} {r['decision']:<8} {r['raison']}")
        analyse_srv = analyser_services_et_points(res, df_balle=df, court=court, df_joueurs=df_joueurs)
        res = analyse_srv["services"]
        print(f"\n=== {path} ({len(res)} service(s) détecté(s)) ===")
        if not res:
            print("Aucun service détecté.")
            continue
        for r in res:
            if "faute" in r and r["faute"] is True:
                verdict = "FAUTE"
            elif "faute" in r and r["faute"] is False:
                verdict = "ok"
            elif "faute" in r:
                verdict = "?"
            else:
                verdict = "-"
            if r.get("let"):
                verdict = "LET"
            cible = r.get("cote_cible") or "-"
            serveur = r.get("serveur") or "-"
            let_info = ""
            if r.get("filet"):
                let_info = f" filet:{r['filet']['type']}@f{r['filet']['frame_filet']}"
            ace_info = ""
            if r.get("ace") is True:
                ace_info = f" ACE({r.get('ace_motif') or 'pas_de_retour'})"
            elif r.get("ace") is False:
                ace_info = " retour"
            print(
                f"f{r['frame_impact_approx']:>4} | {r['cote']:<7} | srv={serveur} | "
                f"{verdict:<5} -> {cible:<6}{let_info}{ace_info} | S{r.get('numero_service', '-')} | {r['detail']}"
            )
            reb = r.get("rebond")
            print(f"        rebond: f{reb['frame_rebond'] if reb else '-'} "
                  f"px=({reb['x_rebond'] if reb else '-'}, {reb['y_rebond'] if reb else '-'}) "
                  f"m={r.get('rebond_m', '-')} | {r.get('detail_faute', '-')}")
        pts = analyse_srv["points"]
        print(f"--- Points services : Proche {pts['proche']} - {pts['lointain']} Lointain ---")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Usage : python analyse\\test_service.py test\\ts2_ball.csv --players-csv test\\ts2_joueurs.csv --court court.json [--journal]")
    else:
        main()