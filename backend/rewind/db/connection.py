"""Database connection and schema migrations."""

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"


def connect(database_url: str) -> psycopg.Connection:
    """Open a connection with the schema up to date and vector support registered."""
    conn = psycopg.connect(database_url)
    try:
        migrate(conn)
        register_vector(conn)
        conn.commit()
    except BaseException:
        conn.close()
        raise
    return conn


def migrate(conn: psycopg.Connection) -> list[str]:
    """Apply each migrations/*.sql file once, in name order. Returns those applied."""
    applied = []
    with conn.transaction():
        # Stops two processes that start together from both running the same migration.
        conn.execute("SELECT pg_advisory_xact_lock(727301)")
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name text PRIMARY KEY)")
        done = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}
        for path in sorted(MIGRATIONS.glob("*.sql")):
            if path.name not in done:
                conn.execute(path.read_text())
                conn.execute("INSERT INTO schema_migrations VALUES (%s)", (path.name,))
                applied.append(path.name)
    return applied
