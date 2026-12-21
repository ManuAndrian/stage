-- =====================================================================
-- Script de création : t_joueur, t_match, t_sets, t_jeux  (PostgreSQL)
-- Les FK vers les autres tables (club, court, catégorie, etc.) sont
-- laissées en commentaire : à activer quand ces tables existeront.
-- =====================================================================

-- ---------------------------------------------------------------------
-- 1) t_joueur
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS t_joueur (
    id              SERIAL PRIMARY KEY,
    first_name      TEXT,
    last_name       TEXT,
    gender          TEXT,
    birth_date      DATE,
    phone           TEXT,
    email           TEXT,
    address         TEXT,
    nationality     TEXT,
    categorie_id    INTEGER,
    club_id         INTEGER,
    father          TEXT,
    father_phone    TEXT,
    father_email    TEXT,
    mother          TEXT,
    mother_phone    TEXT,
    mother_email    TEXT,
    photo           BYTEA,
    notes           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
    -- FK optionnelles (tables pas encore créées) :
    -- ,CONSTRAINT fk_joueur_categorie FOREIGN KEY (categorie_id) REFERENCES t_categories(id)
    -- ,CONSTRAINT fk_joueur_club      FOREIGN KEY (club_id)      REFERENCES t_clubs(id)
);

-- ---------------------------------------------------------------------
-- 2) t_match
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS t_match (
    id                          SERIAL PRIMARY KEY,
    player_a_id                 INTEGER NOT NULL,
    player_b_id                 INTEGER NOT NULL,
    winner_id                   INTEGER,
    categorie_id                INTEGER,
    match_format_id             INTEGER,
    match_date                  DATE,
    court_id                    INTEGER,
    club_id                     INTEGER,
    tournament_id               INTEGER,
    location                    TEXT,
    status                      TEXT,
    stat_profile_id             INTEGER,

    -- Règles du match
    sets_to_win                 INTEGER,
    games_to_win_set            INTEGER,
    games_difference_to_win_set INTEGER NOT NULL DEFAULT 2,
    tie_break_enabled           BOOLEAN NOT NULL DEFAULT TRUE,
    tie_break_trigger_games     INTEGER,
    tie_break_points            INTEGER NOT NULL DEFAULT 7,
    tie_break_difference        INTEGER NOT NULL DEFAULT 2,
    no_ad                       BOOLEAN NOT NULL DEFAULT FALSE,
    no_let                      BOOLEAN NOT NULL DEFAULT FALSE,
    super_tie_break_last_set    BOOLEAN NOT NULL DEFAULT FALSE,
    super_tie_break_points      INTEGER NOT NULL DEFAULT 10,
    super_tie_break_difference  INTEGER NOT NULL DEFAULT 2,

    -- Horaires
    scheduled_start_time        TIMESTAMPTZ,
    actual_start_time           TIMESTAMPTZ,
    actual_end_time             TIMESTAMPTZ,

    created_by_user_id          INTEGER,
    notes                       TEXT,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT fk_match_player_a FOREIGN KEY (player_a_id) REFERENCES t_joueur(id),
    CONSTRAINT fk_match_player_b FOREIGN KEY (player_b_id) REFERENCES t_joueur(id),
    CONSTRAINT fk_match_winner   FOREIGN KEY (winner_id)   REFERENCES t_joueur(id),
    CONSTRAINT chk_match_distinct_players CHECK (player_a_id <> player_b_id)
    -- FK optionnelles (tables pas encore créées) :
    -- ,CONSTRAINT fk_match_categorie       FOREIGN KEY (categorie_id)       REFERENCES t_categories(id)
    -- ,CONSTRAINT fk_match_match_format    FOREIGN KEY (match_format_id)    REFERENCES t_match_formats(id)
    -- ,CONSTRAINT fk_match_court           FOREIGN KEY (court_id)           REFERENCES t_courts(id)
    -- ,CONSTRAINT fk_match_club            FOREIGN KEY (club_id)            REFERENCES t_clubs(id)
    -- ,CONSTRAINT fk_match_tournament      FOREIGN KEY (tournament_id)      REFERENCES t_tournaments(id)
    -- ,CONSTRAINT fk_match_stat_profile    FOREIGN KEY (stat_profile_id)    REFERENCES t_stat_profiles(id)
    -- ,CONSTRAINT fk_match_created_by_user FOREIGN KEY (created_by_user_id") REFERENCES t_utilisateur(id)
);

ALTER TABLE t_match
  ADD COLUMN video_job_id    TEXT,
  ADD COLUMN video_fps       REAL,
  ADD COLUMN video_width     INTEGER,
  ADD COLUMN video_height    INTEGER,
  ADD COLUMN video_frames    INTEGER,
  ADD COLUMN video_duration_s REAL;

-- ---------------------------------------------------------------------
-- 3) t_sets
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS t_sets (
    id             SERIAL PRIMARY KEY,
    match_id       INTEGER NOT NULL,
    set_number     INTEGER,
    player_a_games INTEGER NOT NULL DEFAULT 0,
    player_b_games INTEGER NOT NULL DEFAULT 0,
    notes          TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT fk_sets_match FOREIGN KEY (match_id) REFERENCES t_match(id) ON DELETE CASCADE
);

-- ---------------------------------------------------------------------
-- 4) t_jeux
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS t_jeux (
    id              SERIAL PRIMARY KEY,
    set_id          INTEGER NOT NULL,
    game_number     INTEGER,
    server_id       INTEGER,
    player_a_points INTEGER NOT NULL DEFAULT 0,
    player_b_points INTEGER NOT NULL DEFAULT 0,
    is_tie_break    BOOLEAN NOT NULL DEFAULT FALSE,
    notes           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT fk_jeux_set    FOREIGN KEY (set_id)    REFERENCES t_sets(id) ON DELETE CASCADE,
    CONSTRAINT fk_jeux_server FOREIGN KEY (server_id) REFERENCES t_joueur(id)

);

ALTER TABLE t_jeux
    ADD COLUMN IF NOT EXISTS winner_id INTEGER REFERENCES t_joueur(id),
    ADD COLUMN IF NOT EXISTS final_score_a TEXT,
    ADD COLUMN IF NOT EXISTS final_score_b TEXT,
    ADD COLUMN IF NOT EXISTS ended_at TIMESTAMPTZ;

    CREATE TABLE IF NOT EXISTS t_historique_points (
    id             SERIAL PRIMARY KEY,
    jeu_id         INTEGER NOT NULL,
    point_number   INTEGER NOT NULL,
    winner_id      INTEGER,
    score_a        TEXT NOT NULL,
    score_b        TEXT NOT NULL,
    reason         TEXT NOT NULL,
    frame_index    INTEGER,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT fk_hist_points_jeu    FOREIGN KEY (jeu_id)    REFERENCES t_jeux(id) ON DELETE CASCADE,
    CONSTRAINT fk_hist_points_winner FOREIGN KEY (winner_id) REFERENCES t_joueur(id)
);

-- ---------------------------------------------------------------------
-- Index utiles
-- ---------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_match_player_a ON t_match(player_a_id);
CREATE INDEX IF NOT EXISTS idx_match_player_b ON t_match(player_b_id);
CREATE INDEX IF NOT EXISTS idx_match_winner   ON t_match(winner_id);
CREATE INDEX IF NOT EXISTS idx_sets_match     ON t_sets(match_id);
CREATE INDEX IF NOT EXISTS idx_jeux_set       ON t_jeux(set_id);
CREATE INDEX IF NOT EXISTS idx_jeux_server    ON t_jeux(server_id);