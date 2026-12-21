CREATE TABLE t_leagues (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name VARCHAR(150) NOT NULL,
    acronym VARCHAR(30),
    country VARCHAR(100),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE t_sections (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name VARCHAR(150) NOT NULL,
    acronym VARCHAR(30),
    league_id INTEGER NOT NULL,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_sections_league
        FOREIGN KEY (league_id)
        REFERENCES t_leagues(id)
);

CREATE TABLE t_match_formats (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code VARCHAR(30),
    name VARCHAR(100) NOT NULL,
    sets_to_win INTEGER NOT NULL,
    games_to_win_set INTEGER NOT NULL,
    games_difference_to_win_set INTEGER DEFAULT 2,
    tie_break_enabled BOOLEAN DEFAULT TRUE,
    tie_break_trigger_games INTEGER,
    tie_break_points INTEGER DEFAULT 7,
    tie_break_difference INTEGER DEFAULT 2,
    no_ad BOOLEAN DEFAULT FALSE,
    no_let BOOLEAN DEFAULT FALSE,
    super_tie_break_last_set BOOLEAN DEFAULT FALSE,
    super_tie_break_points INTEGER DEFAULT 10,
    super_tie_break_difference INTEGER DEFAULT 2,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE t_categorie(
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code VARCHAR(20),
    label VARCHAR(100),
    gender VARCHAR(20),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);


CREATE TABLE t_club (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name VARCHAR(150) NOT NULL,
    acronym VARCHAR(20),
    city VARCHAR(100),
    court_count INTEGER,
    section_id INTEGER NOT NULL,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_club_section
        FOREIGN KEY (section_id)
        REFERENCES t_sections(id)
);

CREATE TABLE t_tournaments (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name VARCHAR(150) NOT NULL,
    description TEXT,
    location VARCHAR(150),
    organizer_id INTEGER,
    start_date DATE,
    end_date DATE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE t_tournament_entries (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tournament_category_id INTEGER NOT NULL,
    player_id INTEGER NOT NULL,
    seed INTEGER,
    status VARCHAR(30),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_tournament_entries_category
        FOREIGN KEY (tournament_category_id)
        REFERENCES t_tournament_categories(id),

    CONSTRAINT fk_tournament_entries_player
        FOREIGN KEY (player_id)
        REFERENCES t_players(id)
);

CREATE TABLE t_tournament_categories (
    id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name VARCHAR(100),
    tournament_id INTEGER REFERENCES t_tournaments(id),
    categorie_id INTEGER REFERENCES t_categories(id),
    match_format_id INTEGER REFERENCES t_match_formats(id),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- =========================================
-- 1. INSERTION DES LIGUES
-- =========================================

INSERT INTO t_leagues (name, acronym, country)
VALUES
('Ligue Analamanga', 'ANL', 'Madagascar'),
('Ligue Atsinanana', 'ATS', 'Madagascar'),
('Ligue Boeny', 'BOE', 'Madagascar'),
('Ligue Vakinankaratra', 'VAK', 'Madagascar'),
('Ligue Haute Matsiatra', 'HMA', 'Madagascar');


-- =========================================
-- 2. INSERTION DES SECTIONS
-- =========================================

INSERT INTO t_sections (name, acronym, league_id)
VALUES
('Section Analamanga', 'ANL', 1),
('Section Atsinanana', 'ATS', 2),
('Section Boeny', 'BOE', 3),
('Section Vakinankaratra', 'VAK', 4),
('Section Haute Matsiatra', 'HMA', 5);


-- =========================================
-- 3. INSERTION DES CLUBS
-- =========================================

INSERT INTO t_club
(name, acronym, city, court_count, section_id)
VALUES
('A.C.S.A', 'ACSA', 'Antananarivo', 12, 1),
('T.C.M', 'TCM', 'Mahajanga', 6, 3),
('Toamasina TC', 'TTC', 'Toamasina', 4, 2),
('ASUT', 'ASUT', 'Antananarivo', 8, 1),
('Antsirabe SC', 'ASC', 'Antsirabe', 3, 4),
('URC Club', 'URC', 'Fianarantsoa', 2, 5);


-- =========================================
-- 4. INSERTION DES CATEGORIES
-- =========================================

INSERT INTO t_categorie (code, label, gender)
VALUES
('U10', 'Moins de 10 ans', 'MIXTE'),
('U12', 'Moins de 12 ans', 'M'),
('U12F', 'Moins de 12 ans', 'F'),
('U14', 'Moins de 14 ans', 'M'),
('U14F', 'Moins de 14 ans', 'F'),
('U16', 'Moins de 16 ans', 'M'),
('U16F', 'Moins de 16 ans', 'F'),
('U18', 'Moins de 18 ans', 'M'),
('U18F', 'Moins de 18 ans', 'F'),
('SENIOR_M', 'Senior', 'M'),
('SENIOR_F', 'Senior', 'F'),
('VETERAN', 'Vétérans', 'MIXTE');


-- =========================================
-- 5. VERIFICATION DES DONNEES
-- =========================================

-- Ligues et sections
SELECT
    l.name AS ligue,
    s.name AS section
FROM t_leagues l
JOIN t_sections s ON s.league_id = l.id
ORDER BY l.id;

-- Clubs et leurs sections
SELECT
    c.name AS club,
    c.city AS ville,
    c.court_count AS nombre_courts,
    s.name AS section
FROM t_clubs c
JOIN t_sections s ON s.id = c.section_id
ORDER BY c.id;

-- Categories
SELECT *
FROM t_categories
ORDER BY id;
