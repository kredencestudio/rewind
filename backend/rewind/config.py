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
    max_upload_gb: float = 20

    # Frames for search
    sample_fps: float = 1.0
    skip_unchanged: bool = True
    # Largest brightness change in any part of the picture, 0 to 255, that counts as "unchanged".
    change_threshold: float = 6.0
    # Keep a frame at least this often, in case the change detector misses something small.
    max_gap_s: float = 10.0
    clip_model: str = "ViT-B-32"
    # A pretrained tag known to OpenCLIP, or a path to a weights file.
    clip_weights: str = "laion2b_s34b_b79k"
    embed_batch_size: int = 32

    # Tracking and events
    yolo_weights: str = "yolov8s.pt"
    track_fps: float = 5.0

    # Search
    top_k: int = 5
    # Two hits closer than this are treated as the same moment.
    merge_gap_s: float = 5.0
    # How far above the camera's usual view a frame must score to count as a match.
    match_margin: float = 0.04

    # Agent
    ollama_url: str = "http://localhost:11434"
    agent_model: str = "qwen3:4b-instruct"
    agent_timeout_s: float = 300
