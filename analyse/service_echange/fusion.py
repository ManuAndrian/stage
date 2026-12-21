import sys
from pathlib import Path

import pandas as pd

ANALYSE = Path(__file__).resolve().parent.parent
if str(ANALYSE) not in sys.path:
    sys.path.insert(0, str(ANALYSE))

import chemins  # noqa: F401  (ajoute la racine, models/ et les sous-dossiers à sys.path)

try:
    from .service import analyser_services_et_points, detecter_services_df_v2
except ImportError:
    from service import analyser_services_et_points, detecter_services_df_v2


def fusionner_classes_et_services(classes, services, fps=30.0, tol_frames=4):
    """Injecte ou associe les services détectés dans la liste `classes` de separation.py."""
    evts = [dict(c) for c in (classes or [])]
    fps_val = max(float(fps or 30.0), 1e-6)

    for s in (services or []):
        f_imp = float(s["frame_impact_approx"])
        candidats = [
            e for e in evts
            if abs(float(e.get("image", -999999.0)) - f_imp) <= tol_frames
        ]
        proche = (
            min(candidats, key=lambda e: abs(float(e.get("image", 0.0)) - f_imp))
            if candidats
            else None
        )

        faute_srv = bool(s.get("faute")) if s.get("faute") is not None else False
        motif_srv = s.get("type_faute") if faute_srv else None

        infos = {
            "source": "service",
            "cote": s.get("cote"),
            "frame_toss": s.get("frame_toss"),
            "serveur": s.get("serveur"),
            "cote_xm": s.get("cote_xm"),
            "let": bool(s.get("let", False)),
            "faute_service": s.get("faute"),
            "type_faute_service": s.get("type_faute"),
            "detail_faute_service": s.get("detail_faute"),
            "rebond_service": s.get("rebond"),
            "numero_service": s.get("numero_service"),
            "point_gagnant": s.get("point_gagnant"),
            "ace": s.get("ace"),
            "ace_motif": s.get("ace_motif"),
        }

        if proche is not None:
            proche.update(infos)
            if faute_srv:
                proche["faute_point"] = True
                if not proche.get("motif_faute"):
                    proche["motif_faute"] = motif_srv
        else:
            evts.append({
                "image": f_imp,
                "t": f_imp / fps_val,
                "cote": s.get("cote") or "proche",
                "type": "service",
                "fiabilite": "détecté (service)",
                "raison": s.get("detail_faute") or s.get("detail") or "service détecté",
                "rapport": float("nan"),
                "x": float(s.get("x", 0.0)),
                "y": float(s.get("y", 0.0)),
                "cache": False,
                "plage": None,
                "terrain": None,
                "faute_point": faute_srv,
                "motif_faute": motif_srv,
                "evt": None,
                **infos,
            })

    return sorted(evts, key=lambda e: float(e.get("image", 0.0)))


def analyser_avec_services(
    classes,
    alertes,
    doubles,
    df_ball,
    fps=30.0,
    hauteur_px=1080.0,
    df_joueurs=None,
    court=None,
    tol_frames=4,
    journal=None,
):
    """Prend la sortie de `separer(...)`, détecte les services avec service
    (verdicts : service.py) et retourne `(classes_fusionnees, alertes, doubles, services)`.
    `journal` (liste) reçoit la raison de rejet de chaque apex."""
    services = []
    if df_joueurs is None:
        print("ATTENTION : service nécessite --players-csv, aucun service ne sera détecté.")
    elif df_ball is not None and not df_ball.empty:
        services = detecter_services_df_v2(
            df_ball,
            df_joueurs,
            hauteur_frame=float(hauteur_px or 1080.0),
            court=court,
            journal=journal,
        )
        analyse = analyser_services_et_points(
            services,
            df_balle=df_ball,
            court=court,
            df_joueurs=df_joueurs,
        )
        if isinstance(analyse, dict) and "services" in analyse:
            services = analyse["services"]

    classes_fusionnees = fusionner_classes_et_services(
        classes, services, fps=fps, tol_frames=tol_frames
    )

    # Événements entre une faute de service et la remise en jeu suivante :
    # ce sont des rebonds de préparation, pas un échange -> neutralisés.
    try:
        from .separation import ignorer_apres_faute_service
    except ImportError:
        from separation import ignorer_apres_faute_service
    classes_fusionnees, doubles = ignorer_apres_faute_service(
        classes_fusionnees, doubles, services, fps=fps
    )

    return classes_fusionnees, alertes, doubles, services