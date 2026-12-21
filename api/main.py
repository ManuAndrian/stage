from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routes.auth import router as auth_router
from routes.matches import router as matches_router
from api.analyse.routes.job_routes import router as job_routes
from routes.joueur import router as joueur_routes
from routes.club import router as clubs_router
from routes.categorie import router as categories_router

app = FastAPI(title="API Analyse Tennis", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    # Origines du frontend Vite (dev) — à adapter pour la prod
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(matches_router)
app.include_router(job_routes)
app.include_router(joueur_routes)
app.include_router(clubs_router)
app.include_router(categories_router)


@app.get("/health")
def health_check():
    return {"status": "ok"}