from pydantic import BaseModel
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    email: str
    password: str


class UtilisateurOut(BaseModel):
    id: int
    first_name: str | None = None
    last_name: str | None = None
    email: str
    roles: list[str] = []


class LoginResponse(BaseModel):
    user: UtilisateurOut


class PointHistoriqueOut(BaseModel):
    point_number: int
    type: str
    server_id: str | None = None
    winner_id: str | None = None
    score_after: str
    video_frame: int | None = None
    video_timestamp_sec: float | None = None
    alert: str | None = None

class JeuResumeOut(BaseModel):
    game_number: int
    server_id: str | None = None          # Serveur du jeu
    winner_id: str | None = None          # Vainqueur du jeu (None si le jeu n'est pas encore gagné)
    final_score: str | None = None        # Score cumulé des jeux dans le set (ex. "1-0")
    points_score: str | None = None       # Score de points dans le jeu (ex. "40-30")
    is_finished: bool = False


class SetResumeOut(BaseModel):
    set_number: int
    score_games: str                      # Ex. "1-0"

class MatchResumeOut(BaseModel):
    match_id: str
    status: str | None = None             # ex. "en_cours", "termine"
    winner_id: str | None = None          # id du joueur gagnant si match terminé
    duree_video_sec: float | None = None  # temps du dernier point (frame max / fps)
    current_set: SetResumeOut | None = None
    games: list[JeuResumeOut]
    players: dict[str, str] = {}          # id joueur -> nom affiché

class MatchScoreResponse(BaseModel):
    match_id: str
    total_points: int
    points: list[PointHistoriqueOut]
    players: dict[str, str] = {}          # id joueur -> nom affiché


###### ANALYSE WEB PIPELINE

from typing import Literal
from pydantic import BaseModel, Field, model_validator

class VideoMeta(BaseModel):
    fps: float
    frames: int
    width: int
    height: int
    duree_s: Optional[float] = None


class StatutJob(BaseModel):
    job_id: str
    state: str                    # created | uploaded | court_ok | running | review_ready | saved | error
    progress: int                 # 0..100
    step: str
    error: Optional[str] = None
    updated_at: str
    video: Optional[VideoMeta] = None


class JobCree(BaseModel):
    job_id: str
    statut: StatutJob




class CourtRequest(BaseModel):
    coins_px: list[tuple[float, float]] = Field(..., min_length=4, max_length=4)
    kind: Literal["doubles", "simples"] = "doubles"   # géométrie des coins cliqués
    double: bool = False                              # format du match (verdicts)

    model_config = {
        "json_schema_extra": {
            "example": {
                "coins_px": [[600, 300], [1300, 300], [1750, 900], [150, 900]],
                "kind": "doubles",
                "double": False,
            }
        }
    }

class AnalyseRequest(BaseModel):
    proche_initial: Literal["A", "B"] = "A"

class JoueursRequest(BaseModel):
    id_a: int = Field(..., ge=1)          # t_joueur.id de la personne "A"
    id_b: int = Field(..., ge=1)          # t_joueur.id de la personne "B"
    proche_initial: Literal["A", "B"]     # qui est côté proche au début de la vidéo

    @model_validator(mode="after")
    def joueurs_differents(self):
        if self.id_a == self.id_b:
            raise ValueError("Les deux joueurs doivent être différents")
        return self

        ##########""