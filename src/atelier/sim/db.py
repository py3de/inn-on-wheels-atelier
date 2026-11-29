"""Write the world to DuckDB (local) or PostgreSQL (cloud).

Observed tables go to the main schema. Hidden tables go to a separate `hidden` schema, so a model
or agent can be given access to `main` only.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .world import World


def write_world(world: World, url: str) -> str:
    if url.startswith("duckdb:///"):
        return _write_duckdb(world, url.removeprefix("duckdb:///"))
    if url.startswith(("postgresql://", "postgresql+psycopg://")):
        return _write_postgres(world, url)
    raise ValueError(f"Unsupported database url: {url}")


def _write_duckdb(world: World, path: str) -> str:
    import duckdb

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).unlink(missing_ok=True)  # always rebuild from scratch
    con = duckdb.connect(path)
    try:
        con.execute("CREATE SCHEMA hidden")
        for name, df in world.observed.items():
            con.register("_df", df)
            con.execute(f"CREATE TABLE main.{name} AS SELECT * FROM _df")
            con.unregister("_df")
        for name, df in world.hidden.items():
            con.register("_df", df)
            con.execute(f"CREATE TABLE hidden.{name} AS SELECT * FROM _df")
            con.unregister("_df")
    finally:
        con.close()
    return path


def _write_postgres(world: World, url: str) -> str:
    from sqlalchemy import create_engine, text

    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS hidden"))
    for name, df in world.observed.items():
        df.to_sql(name, engine, schema="public", if_exists="replace", index=False)
    for name, df in world.hidden.items():
        df.to_sql(name, engine, schema="hidden", if_exists="replace", index=False)
    return url.split("@")[-1]  # never echo credentials


def read_table(path: str, name: str, schema: str = "main") -> pd.DataFrame:
    import duckdb

    con = duckdb.connect(path, read_only=True)
    try:
        return con.execute(f"SELECT * FROM {schema}.{name}").df()
    finally:
        con.close()
