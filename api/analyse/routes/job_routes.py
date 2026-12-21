from fastapi import APIRouter, File, HTTPException, Query, Response, UploadFile

from api.schemas import AnalyseRequest, CourtRequest, JobCree, StatutJob,JoueursRequest
from api.analyse.services import job_service as js
 
from bdd.conn.db_connexion import get_connection
from Entity.Service.Joueur_Service import get_joueur

router = APIRouter(prefix="/api/jobs", tags=["Jobs"])


# ------------------------------------------------------------------ création / statut / suppression
@router.post("", response_model=JobCree, status_code=201)
def creer_job_avec_video(fichier: UploadFile = File(...)):
    """Crée un job et y dépose la vidéo. Si la vidéo est refusée, le job est supprimé."""
    job_id = js.creer_job()
    try:
        js.enregistrer_video(job_id, fichier.file, fichier.filename)
    except js.VideoInvalide as exc:
        js.supprimer_job(job_id)
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        js.supprimer_job(job_id)
        raise
    return {"job_id": job_id, "statut": js.lire_statut(job_id)}


@router.get("/court-defaut")
def lire_court_defaut_route(largeur: int, hauteur: int):
    """Court mémorisé pour cette résolution vidéo (coins déjà cliqués)."""
    d = js.lire_court_defaut(largeur, hauteur)
    if d is None:
        raise HTTPException(status_code=404, detail="Aucun court enregistré pour cette résolution")
    return d


@router.get("/{job_id}", response_model=StatutJob)
def statut_job(job_id: str):
    try:
        return js.lire_statut(job_id)
    except js.JobIntrouvable:
        raise HTTPException(status_code=404, detail="Job introuvable")


@router.delete("/{job_id}", status_code=204)
def supprimer_job(job_id: str):
    try:
        js.supprimer_job(job_id)
    except js.JobIntrouvable:
        raise HTTPException(status_code=404, detail="Job introuvable")


# ------------------------------------------------------------------ court
@router.get("/{job_id}/frame")
def image_video(job_id: str, index: int = Query(0, ge=0)):
    """Image JPEG de la vidéo, pour que le front affiche les clics des 4 coins."""
    try:
        jpeg = js.extraire_image(job_id, index)
    except js.JobIntrouvable:
        raise HTTPException(status_code=404, detail="Job introuvable")
    except js.VideoInvalide as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return Response(content=jpeg, media_type="image/jpeg")


@router.post("/{job_id}/court", response_model=StatutJob)
def definir_court(job_id: str, corps: CourtRequest):
    try:
        js.enregistrer_court(job_id, corps.coins_px, corps.kind, corps.double)
    except js.JobIntrouvable:
        raise HTTPException(status_code=404, detail="Job introuvable")
    except js.CourtInvalide as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return js.lire_statut(job_id)


# ------------------------------------------------------------------ analyse
@router.post("/{job_id}/analyse", response_model=StatutJob, status_code=202)
def lancer_analyse(job_id: str):
    try:
        js.lancer_analyse(job_id)
    except js.JobIntrouvable:
        raise HTTPException(status_code=404, detail="Job introuvable")
    except js.EtatIncorrect as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return js.lire_statut(job_id)

@router.get("/{job_id}/resultat")
def resultat(job_id: str):
    try:
        return js.lire_resultat(job_id)
    except js.JobIntrouvable:
        raise HTTPException(status_code=404, detail="Job introuvable")
    except js.EtatIncorrect as exc:
        s = js.lire_statut(job_id)
        raise HTTPException(status_code=409, detail={
            "message": str(exc),
            "state": s["state"],
            "progress": s["progress"],
            "step": s["step"],
            "error": s["error"],
        })


@router.put("/{job_id}/joueurs", response_model=JoueursRequest)
def choisir_joueurs(job_id: str, corps: JoueursRequest):
    """Enregistre dans le job le choix des deux joueurs. Vérifie qu'ils existent en base."""
    try:
        js.lire_statut(job_id)                     
    except js.JobIntrouvable:
        raise HTTPException(status_code=404, detail="Job introuvable")

    for lettre, jid in (("A", corps.id_a), ("B", corps.id_b)):
        if get_joueur(jid, get_connection) is None:
            raise HTTPException(status_code=404, detail=f"Joueur {lettre} (id {jid}) introuvable")

    try:
        return js.ecrire_joueurs(job_id, corps.id_a, corps.id_b, corps.proche_initial)
    except js.JoueursInvalides as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except js.EtatIncorrect as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/{job_id}/joueurs")
def lire_choix_joueurs(job_id: str):
    try:
        choix = js.lire_joueurs(job_id)
    except js.JobIntrouvable:
        raise HTTPException(status_code=404, detail="Job introuvable")
    if choix is None:
        raise HTTPException(status_code=404, detail="Joueurs pas encore choisis")
    return choix