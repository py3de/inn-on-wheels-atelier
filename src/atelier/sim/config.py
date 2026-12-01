"""Typed, validated simulation config (loaded from YAML)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class Region(BaseModel):
    share: float = Field(gt=0, le=1)
    spend_mult: float = Field(gt=0)
    po_access: float = Field(ge=0, le=1)


class CarModel(BaseModel):
    base_price: float = Field(gt=0)
    bespoke_share: float = Field(gt=0, lt=1)
    popularity: float = Field(gt=0)


class Clients(BaseModel):
    collector_rate: float = Field(ge=0, le=1)
    wealth_sigma: float = Field(gt=0)
    age_missing_rate: float = Field(ge=0, lt=1)
    channel_missing_max: float = Field(ge=0, lt=1)


class Behaviour(BaseModel):
    monthly_purchase_rate: float = Field(gt=0, lt=1)
    collector_purchase_mult: float = Field(ge=1)
    event_boost: float = Field(ge=1)
    app_sessions_per_month: float = Field(ge=0)
    service_rate_per_year: float = Field(ge=0)
    browse_visit_rate_per_year: float = Field(ge=0)


class Treatment(BaseModel):
    randomise: bool = False
    intercept: float
    wealth_coef: float
    engagement_coef: float
    access_coef: float


class Uplift(BaseModel):
    base: float
    art_heritage_coef: float
    first_time_bonus: float
    collector_penalty: float


class Outcome(BaseModel):
    wealth_elasticity: float
    theme_effect: float
    noise_sigma: float = Field(gt=0)


class Notes(BaseModel):
    min_per_client: int = Field(ge=0)
    max_per_client: int = Field(ge=1)
    pii_rate: float = Field(ge=0, le=1)
    typo_rate: float = Field(ge=0, le=1)
    llm_provider: str = "offline"
    cache_path: str = "data/cache/notes_cache.jsonl"


class Database(BaseModel):
    url: str


class SimConfig(BaseModel):
    seed: int
    n_clients: int = Field(gt=0)
    start_date: date
    end_date: date
    regions: dict[str, Region]
    models: dict[str, CarModel]
    themes: list[str]
    taste_concentration: float = Field(gt=0)
    clients: Clients
    behaviour: Behaviour
    treatment: Treatment
    uplift: Uplift
    outcome: Outcome
    notes: Notes
    database: Database

    @model_validator(mode="after")
    def _check(self) -> "SimConfig":
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        total = sum(r.share for r in self.regions.values())
        if abs(total - 1) > 1e-6:
            raise ValueError(f"region shares must sum to 1, got {total:.3f}")
        if self.notes.min_per_client > self.notes.max_per_client:
            raise ValueError("notes.min_per_client > notes.max_per_client")
        for needed in ("art", "heritage"):
            if needed not in self.themes:
                raise ValueError(f"themes must include '{needed}' (used by the uplift formula)")
        return self


def load_config(path: str | Path = "config/default.yaml", **overrides) -> SimConfig:
    """Load YAML config. Top-level overrides, e.g. load_config(n_clients=500, seed=1)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw.update(overrides)
    return SimConfig.model_validate(raw)
