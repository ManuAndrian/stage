import sys
from datetime import date, datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

# Permet d'exécuter l'API depuis n'importe quel dossier de travail
_RACINE = str(Path(__file__).resolve().parents[1])
if _RACINE not in sys.path:
    sys.path.insert(0, _RACINE)

from api.schemas import (  # noqa: E402
    JeuResumeOut,
    MatchResumeOut,
    MatchScoreResponse,
    PointHistoriqueOut,
    SetResumeOut,
)

from api.schema.Match import MatchCreate, MatchListeOut, MatchOut

from Entity.Match import Match  # noqa: E402
from Entity.Service.Tennis_service import TennisService  # noqa: E402

FPS_VIDEO = 30.0  # les vidéos analysées sont en 30 fps

_TYPES_POINT = {
    "ace": "ace",
    "double_faute": "double_faute",
    "double_rebond": "double_rebond",
    "faute_dehors": "faute_dehors",
    "non_renvoye": "non_renvoye",
}


def _type_point(reason: str | None) -> str:
    """Type du point déduit de la raison enregistrée ; 'echange' par défaut."""
    return _TYPES_POINT.get((reason or "").strip(), "echange")


_LABELS_POINTS = {0: "0", 1: "15", 2: "30", 3: "40"}


def _aff_points(n: int, autre: int) -> str:
    """Affichage tennis d'un compteur de points dans le jeu."""
    if n <= 3:
        return _LABELS_POINTS[n]
    return "Av" if n > autre else "40"


def _points_score(j) -> str | None:
    """Score de points du jeu : valeurs stockées si le jeu est fini,
    sinon calculé depuis player_a_points / player_b_points."""
    if j.final_score_a is not None or j.final_score_b is not None:
        return f"{j.final_score_a or '-'}-{j.final_score_b or '-'}"
    if j.player_a_points or j.player_b_points:
        return (
            f"{_aff_points(j.player_a_points, j.player_b_points)}"
            f"-{_aff_points(j.player_b_points, j.player_a_points)}"
        )
    return None


def _players_noms(service: TennisService, *ids: int | None) -> dict[str, str]:
    """id joueur -> nom affiché, pour les ids non nuls donnés."""
    noms: dict[str, str] = {}
    for pid in ids:
        if pid is None or str(pid) in noms:
            continue
        joueur = service.joueurs.get_by_id(pid)
        if joueur is None:
            continue
        nom = " ".join(p for p in [joueur.first_name, joueur.last_name] if p)
        noms[str(pid)] = nom or f"Joueur {pid}"
    return noms


router = APIRouter(prefix="/api/matches", tags=["matches"])


@router.post("", response_model=MatchOut, status_code=status.HTTP_201_CREATED)
def create_match(payload: MatchCreate) -> MatchOut:
    """Crée un nouveau match en base."""
    service = TennisService()

    # Vérifier que les deux joueurs existent
    if service.joueurs.get_by_id(payload.player_a_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Joueur A ({payload.player_a_id}) introuvable",
        )
    if service.joueurs.get_by_id(payload.player_b_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Joueur B ({payload.player_b_id}) introuvable",
        )

    match = Match(
        player_a_id=payload.player_a_id,
        player_b_id=payload.player_b_id,
        categorie_id=payload.categorie_id,
        match_format_id=payload.match_format_id,
        match_date=payload.match_date or date.today(),
        court_id=payload.court_id,
        club_id=payload.club_id,
        tournament_id=payload.tournament_id,
        location=payload.location,
        status=payload.status or "en_cours",
        stat_profile_id=payload.stat_profile_id,
        sets_to_win=payload.sets_to_win,
        games_to_win_set=payload.games_to_win_set,
        games_difference_to_win_set=payload.games_difference_to_win_set,
        tie_break_enabled=payload.tie_break_enabled,
        tie_break_trigger_games=payload.tie_break_trigger_games,
        tie_break_points=payload.tie_break_points,
        tie_break_difference=payload.tie_break_difference,
        no_ad=payload.no_ad,
        no_let=payload.no_let,
        super_tie_break_last_set=payload.super_tie_break_last_set,
        super_tie_break_points=payload.super_tie_break_points,
        super_tie_break_difference=payload.super_tie_break_difference,
        scheduled_start_time=payload.scheduled_start_time,
        actual_start_time=datetime.now(timezone.utc),
        created_by_user_id=payload.created_by_user_id,
        notes=payload.notes,
    )

    try:
        service.matchs.inserer(match)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return MatchOut.model_validate(match)


@router.get("/{match_id}", response_model=MatchOut)
def get_match(match_id: str) -> MatchOut:
    """Récupère les informations générales d'un match."""
    try:
        mid: int = int(match_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="match_id doit être un entier")

    service = TennisService()
    match = service.matchs.get_by_id(mid)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Match {match_id} introuvable")

    return MatchOut.model_validate(match)


@router.get("/{match_id}/points", response_model=MatchScoreResponse)
def get_match_points(match_id: str) -> MatchScoreResponse:
    try:
        mid: int = int(match_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="match_id doit être un entier")

    service: TennisService = TennisService()

    match = service.matchs.get_by_id(mid)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Match {match_id} introuvable")

    points: list[PointHistoriqueOut] = []
    ids_joueurs: list[int | None] = [match.player_a_id, match.player_b_id]
    for s in service.sets.lister_par_match(mid):
        for j in service.jeux.lister_par_set(s.id):
            ids_joueurs.append(j.server_id)
            for p in service.historique.lister_par_jeu(j.id):
                frame: int | None = p.frame_index
                ids_joueurs.append(p.winner_id)
                points.append(
                    PointHistoriqueOut(
                        point_number=p.point_number,
                        type=_type_point(p.reason),
                        server_id=str(j.server_id) if j.server_id is not None else None,
                        winner_id=str(p.winner_id) if p.winner_id is not None else None,
                        score_after=f"{p.score_a} - {p.score_b}",
                        video_frame=frame,
                        video_timestamp_sec=(frame / FPS_VIDEO) if frame is not None else None,
                        alert=p.reason,
                    )
                )

    if not points:
        raise HTTPException(status_code=404, detail=f"Aucun point trouvé pour {match_id}")

    return MatchScoreResponse(
        match_id=match_id,
        total_points=len(points),
        points=points,
        players=_players_noms(service, *ids_joueurs),
    )


@router.get("/{match_id}/resume", response_model=MatchResumeOut)
def get_match_resume(match_id: str) -> MatchResumeOut:
    """Resume léger : set actuel + pour chaque jeu le serveur et le vainqueur."""
    try:
        mid: int = int(match_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="match_id doit être un entier")

    service: TennisService = TennisService()

    match = service.matchs.get_by_id(mid)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Match {match_id} introuvable")

    sets = service.sets.lister_par_match(mid)
    if not sets:
        raise HTTPException(status_code=404, detail=f"Aucun set trouvé pour {match_id}")

    current_set: SetResumeOut | None = None
    games: list[JeuResumeOut] = []
    ids_joueurs: list[int | None] = [match.player_a_id, match.player_b_id]
    frame_max: int = 0
    for s in sets:
        current_set = SetResumeOut(
            set_number=s.set_number,
            score_games=f"{s.player_a_games}-{s.player_b_games}",
        )
        # Score cumulé des jeux dans ce set : "1-0", "2-1", ... après chaque jeu
        jeux_a: int = 0
        jeux_b: int = 0
        for j in service.jeux.lister_par_set(s.id):
            ids_joueurs += [j.server_id, j.winner_id]
            for p in service.historique.lister_par_jeu(j.id):
                if p.frame_index is not None and p.frame_index > frame_max:
                    frame_max = p.frame_index
            is_finished: bool = j.winner_id is not None
            if is_finished:
                if j.winner_id == match.player_a_id:
                    jeux_a += 1
                elif j.winner_id == match.player_b_id:
                    jeux_b += 1
            games.append(
                JeuResumeOut(
                    game_number=j.game_number,
                    server_id=str(j.server_id) if j.server_id is not None else None,
                    winner_id=str(j.winner_id) if j.winner_id is not None else None,
                    final_score=f"{jeux_a}-{jeux_b}",
                    points_score=_points_score(j),
                    is_finished=is_finished,
                )
            )

    return MatchResumeOut(
        match_id=match_id,
        status=match.status,
        winner_id=str(match.winner_id) if match.winner_id is not None else None,
        duree_video_sec=(frame_max / FPS_VIDEO) if frame_max else None,
        current_set=current_set,
        games=games,
        players=_players_noms(service, *ids_joueurs),
    )


@router.get("", response_model=list[MatchListeOut])
def lister_matchs() -> list[MatchListeOut]:
    service = TennisService()
    matchs = service.matchs.lister_tous()
    ids = [i for m in matchs for i in (m["player_a_id"], m["player_b_id"])]
    noms = _players_noms(service, *ids)
    return [
        MatchListeOut(
            match_id=m["id"],
            status=m["status"],
            match_date=m["match_date"],
            player_a_id=m["player_a_id"],
            player_b_id=m["player_b_id"],
            player_a=noms.get(str(m["player_a_id"])),
            player_b=noms.get(str(m["player_b_id"])),
            winner_id=m["winner_id"],
        )
        for m in matchs
    ]


    ####### VIDEO MATCH 


    from fastapi.responses import FileResponse
from bdd.conn.db_connexion import get_connection
from api.analyse.services import job_service as js


def _video_du_match(mid: int):
    sql = """SELECT video_job_id, video_fps, video_width, video_height,
                    video_frames, video_duration_s
             FROM t_match WHERE id = %s;"""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (mid,))
            return cur.fetchone()


@router.get("/{match_id}/video")
def get_match_video(match_id: int):
    r = _video_du_match(match_id)
    if r is None or r[0] is None:
        raise HTTPException(404, "Aucune vidéo liée à ce match")
    dispo = js.chemins(r[0])["video"].exists()
    return {"fps": r[1], "width": r[2], "height": r[3],
            "frames": r[4], "duration_s": r[5], "disponible": dispo}


@router.get("/{match_id}/video/fichier")
def get_match_video_fichier(match_id: int):
    r = _video_du_match(match_id)
    if r is None or r[0] is None:
        raise HTTPException(404, "Aucune vidéo liée à ce match")
    chemin = js.chemins(r[0])["video"]
    if not chemin.exists():
        raise HTTPException(404, "Fichier vidéo supprimé")
    return FileResponse(chemin, media_type="video/mp4")
    
    ################