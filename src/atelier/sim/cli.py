"""Command line: python -m atelier.sim.cli --config config/default.yaml"""
from __future__ import annotations

import argparse
import json
import time

from .config import load_config
from .db import write_world
from .world import build_world, summary_stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build the Inn on Wheels simulated client world.")
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument("--n-clients", type=int, help="override n_clients")
    p.add_argument("--seed", type=int, help="override seed")
    p.add_argument("--mlflow", action="store_true", help="log config + summary stats to MLflow")
    args = p.parse_args(argv)

    overrides = {k: v for k, v in {"n_clients": args.n_clients, "seed": args.seed}.items() if v is not None}
    cfg = load_config(args.config, **overrides)

    t0 = time.time()
    world = build_world(cfg)
    target = write_world(world, cfg.database.url)
    stats = summary_stats(world)

    print(f"Built Inn on Wheels world in {time.time() - t0:.1f}s -> {target}")
    for name, df in world.tables.items():
        print(f"  {name:<26} {len(df):>9,} rows")
    print(json.dumps({k: round(v, 3) for k, v in stats.items()}, indent=2))

    if args.mlflow:
        import mlflow  # optional dependency

        mlflow.set_experiment("inn-on-wheels-data")
        with mlflow.start_run(run_name=f"world-seed{cfg.seed}"):
            mlflow.log_params({"seed": cfg.seed, "n_clients": cfg.n_clients,
                               "randomise_visits": cfg.treatment.randomise, "notes": cfg.notes.llm_provider})
            mlflow.log_metrics(stats)
            mlflow.log_artifact(args.config)


if __name__ == "__main__":
    main()
