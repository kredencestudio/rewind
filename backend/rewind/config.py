"""Settings, read from REWIND_* environment variables or the .env file in the repo root."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="REWIND_", env_file=REPO_ROOT / ".env", extra="ignore"
    )

    database_url: str = "postgresql://rewind:rewind@localhost:5433/rewind"
    data_dir: Path = REPO_ROOT / "data"

    sample_fps: float = 1.0
    clip_model: str = "ViT-B-32"
    # A pretrained tag known to OpenCLIP, or a path to a weights file.
    clip_weights: str = "laion2b_s34b_b79k"
    embed_batch_size: int = 32

    top_k: int = 5
    # Two hits closer than this are treated as the same moment.
    merge_gap_s: float = 5.0
