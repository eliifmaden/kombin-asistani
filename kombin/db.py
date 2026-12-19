"""SQLite veritabanı katmanı.

Tüm tablolar baştan oluşturulur; sonraki aşamalar (geri bildirim, favoriler,
tercih ağırlıkları, takvim ayarları) aynı şemayı kullanır.

Google Drive üzerinde SQLite doğrudan çalıştırıldığında dosya kilitlenmesi ve
yarım senkronizasyon sorunları yaşanabilir. Bu yüzden veri Drive'daysa:
  - açılışta Drive'daki dosya /content altına kopyalanır,
  - her yazma işleminden sonra SQLite'ın "backup" API'siyle Drive'a yedeklenir.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    category      TEXT NOT NULL,
    slot          TEXT NOT NULL,
    colors        TEXT NOT NULL DEFAULT '[]',   -- JSON [{name, hex, ratio, neutral}]
    primary_color TEXT,
    pattern       TEXT DEFAULT 'duz',
    styles        TEXT NOT NULL DEFAULT '[]',   -- JSON ["gunluk", ...]
    seasons       TEXT NOT NULL DEFAULT '[]',   -- JSON ["kis", ...]
    warmth        INTEGER NOT NULL,
    formality     INTEGER NOT NULL,
    waterproof    INTEGER NOT NULL DEFAULT 0,
    image_path    TEXT,
    embedding     BLOB,                         -- CLIP vektörü (float32)
    ai_guess      TEXT,                         -- JSON: modelin ilk tahmini (öğrenme için)
    traits        TEXT,                         -- JSON: kesim, boy, kalıp, kumaş (garments.py)
    notes         TEXT,
    is_active     INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS outfits (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    signature   TEXT NOT NULL UNIQUE,           -- sıralı parça kimlikleri: "3-8-12"
    item_ids    TEXT NOT NULL,                  -- JSON [3, 8, 12]
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS recommendations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    outfit_id   INTEGER NOT NULL REFERENCES outfits(id),
    for_date    TEXT NOT NULL,
    style       TEXT,
    score       REAL,
    components  TEXT,                           -- JSON alt puanlar
    context     TEXT,                           -- JSON hava/etkinlik/amaç
    explanation TEXT,                           -- JSON gerekçeler
    accessory_ids TEXT,                         -- JSON [çanta, bere...] (Aşama 3)
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS wear_history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    outfit_id   INTEGER NOT NULL REFERENCES outfits(id),
    worn_date   TEXT NOT NULL,
    recommendation_id INTEGER REFERENCES recommendations(id),
    accessory_ids TEXT,                         -- JSON (Aşama 3)
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    outfit_id   INTEGER NOT NULL REFERENCES outfits(id),
    recommendation_id INTEGER REFERENCES recommendations(id),
    rating      INTEGER NOT NULL,               -- +1 beğendim, -1 beğenmedim
    reasons     TEXT,                           -- JSON ["renk", "fazla_resmi", ...] (feedback.REASONS)
    comment     TEXT,
    style       TEXT,                           -- kombinin stili (Aşama 5)
    item_ids    TEXT,                           -- JSON: nedenin hedeflediği parçalar (Aşama 5)
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS favorites (
    outfit_id   INTEGER PRIMARY KEY REFERENCES outfits(id),
    note        TEXT,                           -- ör. "Cuma ofis kombini" (Aşama 3)
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS preference_weights (
    feature     TEXT PRIMARY KEY,               -- "color:bordo", "style:spor", "category:kot"
    weight      REAL NOT NULL DEFAULT 0,
    n           INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS settings (
    key         TEXT PRIMARY KEY,
    value       TEXT
);
CREATE INDEX IF NOT EXISTS idx_wear_date ON wear_history(worn_date);
CREATE INDEX IF NOT EXISTS idx_items_active ON items(is_active, slot);
"""

# Önceki aşamalarda oluşturulmuş veritabanlarına sonradan eklenen sütunlar.
# Drive'daki eski kombin.db açıldığında eksik sütunlar otomatik eklenir, veri kaybolmaz.
MIGRATIONS = [
    ("recommendations", "accessory_ids", "TEXT"),
    ("wear_history", "accessory_ids", "TEXT"),
    ("favorites", "note", "TEXT"),
    ("feedback", "style", "TEXT"),
    ("feedback", "item_ids", "TEXT"),
    ("items", "traits", "TEXT"),
]


class Database:
    def __init__(self, path: str | Path, work_copy: str | Path | None = None):
        """path: kalıcı dosya (ör. Drive). work_copy verilirse onun üzerinde çalışılır."""
        self.persist_path = Path(path)
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        self.work_path = Path(work_copy) if work_copy else self.persist_path
        if self.work_path != self.persist_path and self.persist_path.exists():
            shutil.copy2(self.persist_path, self.work_path)
        self.conn = sqlite3.connect(self.work_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()
        self._sync()

    def _migrate(self) -> None:
        for table, column, sql_type in MIGRATIONS:
            existing = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")

    # -- temel yardımcılar -------------------------------------------------
    def _sync(self) -> None:
        if self.work_path == self.persist_path:
            return
        dst = sqlite3.connect(self.persist_path)
        try:
            self.conn.backup(dst)
        finally:
            dst.close()

    @contextmanager
    def write(self):
        """Yazma bloğu: başarılıysa commit + Drive yedeği, hata olursa rollback."""
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        self._sync()

    def query(self, sql: str, params: tuple | list = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, params).fetchall()

    def query_one(self, sql: str, params: tuple | list = ()):
        return self.conn.execute(sql, params).fetchone()

    # -- ayarlar -------------------------------------------------------------
    def get_setting(self, key: str, default=None):
        row = self.query_one("SELECT value FROM settings WHERE key = ?", (key,))
        return json.loads(row["value"]) if row else default

    def set_setting(self, key: str, value) -> None:
        with self.write() as c:
            c.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value, ensure_ascii=False)),
            )

    def close(self) -> None:
        self._sync()
        self.conn.close()


def open_database(config) -> Database:
    """Config'e göre veritabanını açar (Drive'daysa yerel çalışma kopyasıyla)."""
    work = Path("/content/kombin_work.db") if config.on_drive else None
    return Database(config.db_path, work_copy=work)
