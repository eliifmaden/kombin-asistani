"""Dosya yolları ve ayarlar.

Colab'da veriler Google Drive'da (MyDrive/KombinAsistani) tutulur, böylece
oturum kapansa da gardırop kaybolmaz. Drive bağlı değilse yerel klasör kullanılır.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DRIVE_ROOT = Path("/content/drive/MyDrive")


@dataclass
class Config:
    data_dir: Path

    @property
    def db_path(self) -> Path:
        return self.data_dir / "kombin.db"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def on_drive(self) -> bool:
        return str(self.data_dir).startswith(str(DRIVE_ROOT))

    def ensure(self) -> "Config":
        self.images_dir.mkdir(parents=True, exist_ok=True)
        return self


def default_config(data_dir: str | Path | None = None) -> Config:
    """Öncelik: parametre > KOMBIN_DATA_DIR ortam değişkeni > Drive > ./kombin_data"""
    if data_dir is None:
        data_dir = os.environ.get("KOMBIN_DATA_DIR")
    if data_dir is None:
        data_dir = DRIVE_ROOT / "KombinAsistani" if DRIVE_ROOT.exists() else Path.cwd() / "kombin_data"
    return Config(Path(data_dir)).ensure()
