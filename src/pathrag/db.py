"""
Postgres + pgvector access layer.

WHY POSTGRES+PGVECTOR (rather than a dedicated vector store):
  * embeddings, image metadata and the QA supervision live in ONE system,
    so ANN search composes with ordinary SQL predicates in a single query
    -- e.g. "nearest neighbours, excluding the query image, excluding
    cross-split duplicates, restricted to the train split" is one
    statement rather than an application-side join.
  * runs natively via Homebrew, avoiding Docker's ~2 GB overhead, which
    matters on an 8 GB machine.
  * pgvector 0.8.x provides both HNSW and IVFFlat, plus exact search by
    simply omitting the index -- all three regimes the evaluation needs.

Connection settings come from the environment so the identical code runs
against localhost and against a Chameleon node with no edits:

    PATHRAG_DSN        full libpq DSN (wins if set)
    PATHRAG_DB_NAME    default: pathrag
    PATHRAG_DB_HOST    default: unset -> local unix socket
    PATHRAG_DB_PORT    default: unset -> 5432
    PATHRAG_DB_USER    default: unset -> current OS user
    PATHRAG_DB_PASSWORD
"""
from __future__ import annotations

import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"

EMBEDDING_TABLES = ("emb_plip", "emb_clip", "emb_plip_caption")
ALL_TABLES = ("images", "qa_pairs", *EMBEDDING_TABLES)


def dsn() -> str:
    """Build a libpq DSN from the environment."""
    explicit = os.environ.get("PATHRAG_DSN")
    if explicit:
        return explicit

    parts = [f"dbname={os.environ.get('PATHRAG_DB_NAME', 'pathrag')}"]
    for env, key in (
        ("PATHRAG_DB_HOST", "host"),
        ("PATHRAG_DB_PORT", "port"),
        ("PATHRAG_DB_USER", "user"),
        ("PATHRAG_DB_PASSWORD", "password"),
    ):
        value = os.environ.get(env)
        if value:
            parts.append(f"{key}={value}")
    return " ".join(parts)


def connect(autocommit: bool = False) -> psycopg.Connection:
    """
    Open a connection with the pgvector type adapter registered.

    Registering the adapter is what lets numpy float32 arrays pass
    straight into a vector(512) column and come back as numpy arrays.
    """
    conn = psycopg.connect(dsn(), autocommit=autocommit)
    register_vector(conn)
    return conn


def apply_schema(conn: psycopg.Connection, schema_path: Path | None = None) -> None:
    """
    Execute sql/schema.sql against the connection.

    NOTE: the schema file resets the project tables before recreating
    them, so any existing rows in images / qa_pairs / emb_* are lost.
    Callers must confirm with the user before invoking this.
    """
    sql = (schema_path or SCHEMA_PATH).read_text()
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def table_counts(conn: psycopg.Connection) -> dict[str, int]:
    """Row count per project table; used for verification and reporting."""
    out: dict[str, int] = {}
    for t in ALL_TABLES:
        row = conn.execute(f"SELECT count(*) FROM {t}").fetchone()
        out[t] = row[0] if row else 0
    return out


def existing_tables(conn: psycopg.Connection) -> list[str]:
    """Project tables that currently exist in the public schema."""
    rows = conn.execute(
        """
        SELECT tablename FROM pg_tables
        WHERE schemaname = 'public' AND tablename = ANY(%s)
        ORDER BY tablename
        """,
        (list(ALL_TABLES),),
    ).fetchall()
    return [r[0] for r in rows]


def pgvector_version(conn: psycopg.Connection) -> str | None:
    row = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    return row[0] if row else None
