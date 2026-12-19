"""Kişisel gardırop: kıyafet ekleme, analiz, listeleme, güncelleme, silme."""
from __future__ import annotations

import io
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import garments as G
from .colors import COLOR_BY_NAME, extract_colors
from .taxonomy import CATEGORIES, PATTERNS, STYLES, default_seasons, styles_for_formality

try:  # iPhone HEIC fotoğrafları için (Colab'da: pip install pillow-heif)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

MAX_IMAGE_SIDE = 1024


@dataclass
class Item:
    id: int
    name: str
    category: str
    slot: str
    colors: list = field(default_factory=list)
    primary_color: str = "gri"
    pattern: str = "duz"
    styles: list = field(default_factory=list)
    seasons: list = field(default_factory=list)
    warmth: int = 2
    formality: int = 2
    waterproof: bool = False
    image_path: str | None = None
    embedding: np.ndarray | None = None
    notes: str | None = None
    is_active: bool = True
    created_at: str | None = None
    traits: dict | None = None         # kesim / boy / kalıp / kumaş olasılıkları (garments.py)

    @property
    def category_tr(self) -> str:
        c = CATEGORIES.get(self.category)
        return c.tr if c else self.category

    @property
    def open_shoe(self) -> bool:
        c = CATEGORIES.get(self.category)
        return bool(c and c.open_shoe)

    @classmethod
    def from_row(cls, row) -> "Item":
        emb = np.frombuffer(row["embedding"], dtype=np.float32) if row["embedding"] else None
        return cls(
            id=row["id"], name=row["name"], category=row["category"], slot=row["slot"],
            colors=json.loads(row["colors"] or "[]"), primary_color=row["primary_color"] or "gri",
            pattern=row["pattern"] or "duz", styles=json.loads(row["styles"] or "[]"),
            seasons=json.loads(row["seasons"] or "[]"), warmth=row["warmth"], formality=row["formality"],
            waterproof=bool(row["waterproof"]), image_path=row["image_path"], embedding=emb,
            notes=row["notes"], is_active=bool(row["is_active"]), created_at=row["created_at"],
            traits=json.loads(row["traits"]) if row["traits"] else None,
        )


def load_image(src) -> Image.Image:
    """PIL görüntüsü, dosya yolu veya bayt dizisi kabul eder; telefon fotoğraflarını düzeltir."""
    if isinstance(src, Image.Image):
        img = src
    elif isinstance(src, (bytes, bytearray, memoryview)):
        img = Image.open(io.BytesIO(bytes(src)))
    else:
        img = Image.open(Path(src))
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


class Wardrobe:
    def __init__(self, db, config, tagger=None):
        self.db = db
        self.config = config
        self.tagger = tagger  # vision.ClothingTagger (yoksa tür elle seçilir)
        self.fetch_image = None  # web: henüz inmemiş fotoğrafı getiren işlev (web/storage.py)

    # ------------------------------------------------------------- analiz
    def analyze(self, image, embedding=None) -> dict:
        """Fotoğrafı analiz eder ama kaydetmez. Sonuç düzeltme formunda gösterilir.
        `embedding`: görüntü vektörü başka yerde (web sitesinde kullanıcının tarayıcısında) hesaplandıysa."""
        img = load_image(image)
        colors = extract_colors(img)
        result = {
            "colors": colors,
            "primary_color": colors[0]["name"] if colors else "gri",
            "category": None, "category_conf": 0.0, "category_top3": [],
            "pattern": "duz", "pattern_conf": 0.0, "styles": [], "embedding": None,
        }
        if self.tagger is None:
            return result
        if embedding is not None and hasattr(self.tagger, "analyze_embedding"):
            try:
                result.update(self.tagger.analyze_embedding(embedding))
            except ValueError:            # bozuk vektör → yapay zekâsız (tür elle seçilir)
                pass
        elif hasattr(self.tagger, "analyze"):
            result.update(self.tagger.analyze(img))
        return result

    @staticmethod
    def defaults_for(category: str, analysis: dict | None = None) -> dict:
        """Kalınlık / resmiyet varsayılanı: türün değeri; model aynı türde bir alt tür
        bulduysa (ör. triko elbise) onun ipucu. Kullanıcı türü değiştirdiyse ipucu kullanılmaz."""
        cat = CATEGORIES[category]
        out = {"warmth": cat.warmth, "formality": cat.formality}
        if analysis and analysis.get("category") == category:
            hints = analysis.get("subtype_hints") or {}
            out.update({k: int(v) for k, v in hints.items() if k in out})
        return out

    # ------------------------------------------------------------- ekleme
    def add_item(self, image, category: str | None = None, *, name: str | None = None,
                 primary_color: str | None = None, pattern: str | None = None,
                 styles: list | None = None, seasons: list | None = None,
                 warmth: int | None = None, formality: int | None = None,
                 waterproof: bool | None = None, notes: str | None = None,
                 analysis: dict | None = None) -> Item:
        img = load_image(image)
        analysis = analysis if analysis is not None else self.analyze(img)
        category = category or analysis.get("category")
        if category not in CATEGORIES:
            raise ValueError(f"Geçersiz veya belirlenemeyen kıyafet türü: {category!r}. "
                             f"Seçenekler: {', '.join(CATEGORIES)}")
        cat = CATEGORIES[category]

        colors = list(analysis.get("colors") or [])
        primary = primary_color or analysis.get("primary_color") or "gri"
        if not colors or colors[0]["name"] != primary:
            # Kullanıcı ana rengi düzelttiyse listenin başına koy
            nc = COLOR_BY_NAME.get(primary)
            colors = [{"name": primary, "hex": nc.hex if nc else "#888888", "ratio": None,
                       "neutral": nc.neutral if nc else True}] + [c for c in colors if c["name"] != primary]

        pattern = pattern or analysis.get("pattern") or "duz"
        if pattern not in PATTERNS:
            pattern = "duz"
        defaults = self.defaults_for(category, analysis)
        warmth = defaults["warmth"] if warmth is None else int(warmth)
        formality = defaults["formality"] if formality is None else int(formality)
        styles = [s for s in (styles if styles is not None else analysis.get("styles") or []) if s in STYLES]
        styles = styles or styles_for_formality(formality)
        seasons = seasons if seasons is not None else default_seasons(category, warmth)
        waterproof = cat.waterproof if waterproof is None else bool(waterproof)
        name = name or f"{primary.capitalize()} {cat.tr.lower()}"

        rel_path = self._save_image(img)
        emb = analysis.get("embedding")
        emb_blob = np.asarray(emb, dtype=np.float32).tobytes() if emb is not None else None
        ai_guess = {k: analysis.get(k) for k in ("category", "category_conf", "subtype", "pattern", "pattern_conf",
                                                 "styles", "primary_color")}

        with self.db.write() as c:
            cur = c.execute(
                """INSERT INTO items(name, category, slot, colors, primary_color, pattern, styles, seasons,
                                     warmth, formality, waterproof, image_path, embedding, ai_guess, notes, traits)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (name, category, cat.slot, json.dumps(colors, ensure_ascii=False), primary, pattern,
                 json.dumps(styles), json.dumps(seasons), warmth, formality, int(waterproof), rel_path,
                 emb_blob, json.dumps(ai_guess, ensure_ascii=False, default=float), notes,
                 json.dumps(G.build(category, emb, lambda: G.silhouette(img)))),
            )
            item_id = cur.lastrowid
        return self.get(item_id)

    def _save_image(self, img: Image.Image) -> str:
        img = img.copy()
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        rel = Path("images") / f"{uuid.uuid4().hex}.jpg"
        img.save(self.config.data_dir / rel, "JPEG", quality=90)
        return rel.as_posix()

    # ------------------------------------------------------------- okuma
    def get(self, item_id: int) -> Item | None:
        row = self.db.query_one("SELECT * FROM items WHERE id = ?", (item_id,))
        return Item.from_row(row) if row else None

    def list_items(self, slot: str | None = None, active_only: bool = True) -> list[Item]:
        sql, params = "SELECT * FROM items WHERE 1=1", []
        if active_only:
            sql += " AND is_active = 1"
        if slot:
            sql += " AND slot = ?"
            params.append(slot)
        return [Item.from_row(r) for r in self.db.query(sql + " ORDER BY slot, id", params)]

    # ------------------------------------------------------------- kesim, boy, kalıp, kumaş
    def _traits_for(self, item: Item, user: dict | None = None) -> dict:
        def sil():
            path = self.image_file(item)
            try:
                return G.silhouette(load_image(path)) if path else None
            except OSError:
                return None
        old = (item.traits or {}).get("user") if user is None else user
        return G.build(item.category, item.embedding, sil, old)

    def ensure_traits(self, items: list[Item]) -> list[Item]:
        """Ayrıntısı henüz çıkarılmamış parçaları (bu özellikten önce eklenenler) tamamlar. Fotoğrafı yeniden
        yüklemek gerekmez: kayıtlı görüntü vektörü ve fotoğraf kullanılır; sonuç bir kez hesaplanıp saklanır."""
        missing = [it for it in items if not G.is_current(it.traits, it.category)]
        for it in missing:
            it.traits = self._traits_for(it)
        if missing:
            with self.db.write() as c:
                c.executemany("UPDATE items SET traits = ? WHERE id = ?", [(json.dumps(it.traits), it.id) for it in missing])
        return items

    def set_details(self, item_id: int, details: dict) -> Item:
        """Kullanıcının elle düzelttiği ayrıntılar; boş bırakılan alan otomatik tahmine döner."""
        item = self.get(item_id)
        with self.db.write() as c:
            c.execute("UPDATE items SET traits = ? WHERE id = ?", (json.dumps(self._traits_for(item, details or {})), item_id))
        return self.get(item_id)

    def image_abspath(self, item: Item) -> Path | None:
        return (self.config.data_dir / item.image_path) if item.image_path else None

    def image_file(self, item: Item) -> Path | None:
        """Parçanın diskteki fotoğrafı; web sitesinde henüz inmediyse önce indirilir. Yoksa None."""
        path = self.image_abspath(item)
        if path and not path.is_file() and self.fetch_image:
            self.fetch_image(item.image_path)
        return path if path and path.is_file() else None

    def summary(self) -> dict:
        rows = self.db.query("SELECT slot, COUNT(*) AS n FROM items WHERE is_active = 1 GROUP BY slot")
        return {r["slot"]: r["n"] for r in rows}

    # ------------------------------------------------------------- güncelleme / silme
    _EDITABLE = {"name", "category", "primary_color", "pattern", "styles", "seasons",
                 "warmth", "formality", "waterproof", "notes"}

    def update_item(self, item_id: int, **fields) -> Item:
        unknown = set(fields) - self._EDITABLE
        if unknown:
            raise ValueError(f"Düzenlenemeyen alan(lar): {unknown}")
        if "category" in fields:
            cat = CATEGORIES[fields["category"]]
            fields["slot"] = cat.slot
            fields.setdefault("warmth", cat.warmth)
            fields.setdefault("formality", cat.formality)
            fields.setdefault("waterproof", cat.waterproof)
        if "primary_color" in fields:
            item = self.get(item_id)
            nc = COLOR_BY_NAME.get(fields["primary_color"])
            colors = [{"name": fields["primary_color"], "hex": nc.hex if nc else "#888888", "ratio": None,
                       "neutral": nc.neutral if nc else True}]
            colors += [c for c in item.colors if c["name"] != fields["primary_color"]]
            fields["colors"] = colors
        for key in ("styles", "seasons", "colors"):
            if key in fields:
                fields[key] = json.dumps(fields[key], ensure_ascii=False)
        if "waterproof" in fields:
            fields["waterproof"] = int(bool(fields["waterproof"]))
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self.db.write() as c:
            c.execute(f"UPDATE items SET {cols} WHERE id = ?", (*fields.values(), item_id))
        return self.get(item_id)

    def delete_item(self, item_id: int, hard: bool = False) -> None:
        """Varsayılan: yumuşak silme (geçmiş kombinler bozulmaz). hard=True: kayıt + fotoğraf silinir."""
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"{item_id} numaralı kıyafet bulunamadı")
        photo = self.image_file(item) if hard else None      # kayıt silinmeden önce: fotoğraf depodan da silinebilsin
        with self.db.write() as c:
            if hard:
                c.execute("DELETE FROM items WHERE id = ?", (item_id,))
            else:
                c.execute("UPDATE items SET is_active = 0 WHERE id = ?", (item_id,))
        if photo:
            photo.unlink()

    def restore_item(self, item_id: int) -> None:
        with self.db.write() as c:
            c.execute("UPDATE items SET is_active = 1 WHERE id = ?", (item_id,))
