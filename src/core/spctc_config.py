"""Frozen configuration for SPCTC: source archive, material families, validation settings and paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ARCHIVE_NAME: str = "superconductivity.zip"
SOURCE_URL: str = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
FEATURES_FILE: str = "train.csv"
FORMULAS_FILE: str = "unique_m.csv"
TARGET: str = "critical_temp"
EXPECTED_ROWS: int = 21263
N_FOLDS: int = 5
FAMILIES: tuple[str, ...] = ("cuprate", "iron-based", "MgB2-type", "other")
HELD_OUT_FAMILIES: tuple[str, ...] = ("cuprate", "iron-based", "MgB2-type")


@dataclass(frozen=True)
class ModelConfig:
    """LightGBM settings (the strongest of Hamidieh's original models was a gradient-boosted tree)."""

    n_estimators: int = 600
    learning_rate: float = 0.05
    num_leaves: int = 63
    random_state: int = 0


@dataclass(frozen=True)
class SpctcPathConfig:
    """Raw archive and outputs."""

    project_root: Path
    archive_path: Path
    artifacts_dir: Path
    results_json_path: Path
    images_dir: Path


@dataclass(frozen=True)
class SpctcPipelineConfig:
    """Master immutable configuration."""

    paths: SpctcPathConfig
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def create_default(cls, root_dir: Path) -> SpctcPipelineConfig:
        """Default paths anchored at the project root."""
        root = root_dir.resolve()
        paths = SpctcPathConfig(project_root=root, archive_path=root / "data" / "raw" / ARCHIVE_NAME,
                                artifacts_dir=root / "artifacts", results_json_path=root / "artifacts" / "results.json",
                                images_dir=root / "images")
        return cls(paths=paths)
