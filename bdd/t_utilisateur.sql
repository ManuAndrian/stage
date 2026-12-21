-- Tables de connexion utilisateurs (PostgreSQL)

-- 1. Comptes utilisateurs
CREATE TABLE IF NOT EXISTS t_utilisateur (
    id            INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    first_name    TEXT,
    last_name     TEXT,
    phone         TEXT,
    email         TEXT UNIQUE,
    password_hash TEXT,
    active        BOOLEAN NOT NULL DEFAULT TRUE,
    notes         TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Rôles disponibles
CREATE TABLE IF NOT EXISTS t_roles (
    id         INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code       TEXT UNIQUE,
    label      TEXT,
    notes      TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);




-- 3. Association utilisateur <-> rôle
CREATE TABLE IF NOT EXISTS t_utilisateur_roles (
    id         INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES t_utilisateur(id) ON DELETE CASCADE,
    role_id    INTEGER NOT NULL REFERENCES t_roles(id) ON DELETE CASCADE,
    notes      TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, role_id)
);

INSERT INTO t_roles (code, label, notes) VALUES
    ('ADMIN',        'Administrateur',        'Accès complet : utilisateurs, clubs, tournois'),
    ('CLUB_MANAGER', 'Responsable de club',   'Gère un club, ses courts, ses joueurs et ses coachs'),
    ('ORGANIZER',    'Organisateur',          'Crée et gère les tournois, catégories et inscriptions'),
    ('COACH',        'Entraîneur',            'Gère ses joueurs et consulte leurs statistiques'),
    ('REFEREE',      'Arbitre',               'Saisie des points en direct pendant un match'),
    ('PLAYER',       'Joueur',                'Consulte ses propres matchs et statistiques'),
    ('PARENT',       'Parent',                'Consulte les matchs et statistiques de son enfant (joueur mineur)'),
    ('GUEST',        'Invité',                'Lecture seule : résultats et classements publics')
ON CONFLICT (code) DO NOTHING;

CREATE INDEX IF NOT EXISTS idx_user_roles_user ON t_utilisateur_roles(user_id);
CREATE INDEX IF NOT EXISTS idx_user_roles_role ON t_utilisateur_roles(role_id);

-- Utilisateur de test (mot de passe : parent123)
INSERT INTO t_utilisateur (first_name, last_name, email, password_hash)
VALUES (
    'Parent',
    'Test',
    'parent@test.com',
    'pbkdf2_sha256$200000$21b49ce91683c0a7c78821730c980574$618fd4acdbf46c062c6dbdbb995f679b6af9801debcc233b603a84d37f0eda8c'
)
ON CONFLICT (email) DO NOTHING;

-- Rôle PARENT
INSERT INTO t_utilisateur_roles (user_id, role_id)
SELECT u.id, r.id
FROM t_utilisateur u, t_roles r
WHERE u.email = 'parent@test.com' AND r.code = 'PARENT'
ON CONFLICT (user_id, role_id) DO NOTHING;