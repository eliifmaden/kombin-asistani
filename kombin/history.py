"""Kombin geçmişi, favoriler ve giyim istatistikleri (Aşama 3).

- Geçmiş: giyilen kombinler, hangi gün, hangi stil ve hava koşulunda giyildiği.
  Yanlışlıkla eklenen bir kayıt silinebilir; öneri dışı (kendi seçtiğiniz) kombinler de
  geçmişe eklenebilir (Recommender.mark_worn).
- Favoriler: kombin bir kez favorilere eklenir; isteğe bağlı bir not alır ("Cuma ofis").
  Favoriler öneri puanında tercih bileşenini yükseltir ve "Favorilerimden öner" ile
  doğrudan önerilebilir (Recommender.recommend_favorites).
- İstatistikler: en çok giyilen parçalar, en çok tekrarlanan kombin, uzun süredir
  giyilmeyen ("unutulan") parçalar.

Veriler mevcut tablolardan okunur: outfits, wear_history, recommendations, favorites.
"""
from __future__ import annotations

import datetime as dt
import json
from collections import Counter

from .taxonomy import OUTFIT_SLOTS


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(s[:10])


class History:
    def __init__(self, db, wardrobe):
        self.db = db
        self.wardrobe = wardrobe

    # ------------------------------------------------------------------ yardımcılar
    def _items(self, ids) -> list:
        items = [self.wardrobe.get(i) for i in ids]
        return [it for it in items if it is not None]

    def _outfit_id(self, outfit) -> int:
        """Outfit nesnesi, parça listesi veya outfit_id kabul eder."""
        if isinstance(outfit, int):
            if self.db.query_one("SELECT 1 FROM outfits WHERE id = ?", (outfit,)) is None:
                raise KeyError(f"{outfit} numaralı kombin bulunamadı")
            return outfit
        items = getattr(outfit, "items", outfit)
        core = [it for it in items if it.slot in OUTFIT_SLOTS]
        if not core:
            raise ValueError("Kombinde en az bir kıyafet (aksesuar dışında) olmalı.")
        ids = sorted(it.id for it in core)
        sig = "-".join(map(str, ids))
        with self.db.write() as c:
            c.execute("INSERT OR IGNORE INTO outfits(signature, item_ids) VALUES (?, ?)", (sig, json.dumps(ids)))
        return self.db.query_one("SELECT id FROM outfits WHERE signature = ?", (sig,))["id"]

    # ------------------------------------------------------------------ geçmiş
    def wear_log(self, days: int | None = 30, start: dt.date | None = None,
                 end: dt.date | None = None) -> list[dict]:
        """Giyilen kombinler, en yeni önce. days=None → tüm geçmiş."""
        end = end or dt.date.today()
        if start is None and days is not None:
            start = end - dt.timedelta(days=days)
        sql = """SELECT w.id, w.worn_date, w.outfit_id, w.accessory_ids, o.item_ids,
                        r.style, r.context, (f.outfit_id IS NOT NULL) AS fav,
                        (SELECT fb.rating FROM feedback fb WHERE fb.outfit_id = w.outfit_id
                         ORDER BY fb.id DESC LIMIT 1) AS fb_rating
                 FROM wear_history w
                 JOIN outfits o ON o.id = w.outfit_id
                 LEFT JOIN recommendations r ON r.id = w.recommendation_id
                 LEFT JOIN favorites f ON f.outfit_id = w.outfit_id
                 WHERE w.worn_date <= ?"""
        params = [end.isoformat()]
        if start is not None:
            sql += " AND w.worn_date >= ?"
            params.append(start.isoformat())
        rows = self.db.query(sql + " ORDER BY w.worn_date DESC, w.id DESC", params)
        out = []
        for r in rows:
            ctx = json.loads(r["context"]) if r["context"] else {}
            out.append({
                "id": r["id"], "date": r["worn_date"], "outfit_id": r["outfit_id"],
                "items": self._items(json.loads(r["item_ids"])),
                "accessories": self._items(json.loads(r["accessory_ids"] or "[]")),
                "style": r["style"], "favorite": bool(r["fav"]),
                "intents": ctx.get("intents") or [],      # Aşama 4: o günkü giyinme amacı
                "weather": self._weather_text(ctx),
                "rating": r["fb_rating"],                 # Aşama 5: kombine verilen son geri bildirim
                "temperature": ctx.get("temperature"),
            })
        return out

    @staticmethod
    def _weather_text(ctx: dict) -> str | None:
        if not ctx or ctx.get("temperature") is None:
            return None
        city = (ctx.get("city") or "").split(",")[0]
        desc = ctx.get("weather_desc")
        parts = [p for p in (city, desc, f"{ctx['temperature']:.0f}°C") if p]
        return " · ".join(parts)

    def delete_wear(self, wear_id: int) -> None:
        """Yanlışlıkla eklenen 'giydim' kaydını siler (kombin ve öneri kayıtları kalır)."""
        with self.db.write() as c:
            cur = c.execute("DELETE FROM wear_history WHERE id = ?", (wear_id,))
            if cur.rowcount == 0:
                raise KeyError(f"{wear_id} numaralı geçmiş kaydı bulunamadı")

    # ------------------------------------------------------------------ favoriler
    def add_favorite(self, outfit, note: str | None = None) -> int:
        """Kombini favorilere ekler (zaten favoriyse notunu günceller). outfit_id döndürür."""
        oid = self._outfit_id(outfit)
        with self.db.write() as c:
            c.execute("INSERT INTO favorites(outfit_id, note) VALUES (?, ?) "
                      "ON CONFLICT(outfit_id) DO UPDATE SET note = COALESCE(excluded.note, favorites.note)",
                      (oid, (note or "").strip() or None))
        return oid

    def remove_favorite(self, outfit) -> None:
        oid = self._outfit_id(outfit)
        with self.db.write() as c:
            c.execute("DELETE FROM favorites WHERE outfit_id = ?", (oid,))

    def is_favorite(self, outfit) -> bool:
        oid = outfit if isinstance(outfit, int) else self._existing_outfit_id(outfit)
        return oid is not None and self.db.query_one("SELECT 1 FROM favorites WHERE outfit_id = ?", (oid,)) is not None

    def _existing_outfit_id(self, outfit) -> int | None:
        items = getattr(outfit, "items", outfit)
        sig = "-".join(str(i) for i in sorted(it.id for it in items if it.slot in OUTFIT_SLOTS))
        row = self.db.query_one("SELECT id FROM outfits WHERE signature = ?", (sig,))
        return row["id"] if row else None

    def favorites(self) -> list[dict]:
        rows = self.db.query(
            """SELECT f.outfit_id, f.note, f.created_at, o.item_ids,
                      COUNT(w.id) AS times_worn, MAX(w.worn_date) AS last_worn
               FROM favorites f JOIN outfits o ON o.id = f.outfit_id
               LEFT JOIN wear_history w ON w.outfit_id = f.outfit_id AND w.worn_date <= ?
               GROUP BY f.outfit_id ORDER BY f.created_at DESC, f.outfit_id DESC""", (dt.date.today().isoformat(),))
        out = []
        for r in rows:
            ids = json.loads(r["item_ids"])
            items = self._items(ids)
            out.append({
                "outfit_id": r["outfit_id"], "note": r["note"], "created_at": r["created_at"],
                "items": items, "times_worn": r["times_worn"], "last_worn": r["last_worn"],
                # parçalardan biri kalıcı silinmiş ya da gardıroptan kaldırılmışsa önerilemez
                "complete": len(items) == len(ids) and all(it.is_active for it in items),
            })
        return out

    # ------------------------------------------------------------------ istatistikler
    def _wear_rows(self, days: int | None):
        today = dt.date.today()                 # ileri tarihe planlananlar henüz giyilmedi, sayılmaz
        sql = """SELECT w.worn_date, w.outfit_id, o.item_ids, w.accessory_ids FROM wear_history w
                 JOIN outfits o ON o.id = w.outfit_id WHERE w.worn_date <= ?"""
        if days is None:
            return self.db.query(sql, (today.isoformat(),))
        start = (today - dt.timedelta(days=days)).isoformat()
        return self.db.query(sql + " AND w.worn_date >= ?", (today.isoformat(), start))

    def item_stats(self, days: int | None = None) -> list[dict]:
        """Her aktif parça için: kaç kez giyildi, en son ne zaman (days=None → tüm zamanlar)."""
        count, last = Counter(), {}
        for r in self._wear_rows(days):
            for iid in json.loads(r["item_ids"]) + json.loads(r["accessory_ids"] or "[]"):
                count[iid] += 1
                last[iid] = max(last.get(iid, ""), r["worn_date"])
        today = dt.date.today()
        out = []
        for it in self.wardrobe.list_items():
            lw = last.get(it.id)
            out.append({"item": it, "times_worn": count[it.id], "last_worn": lw,
                        "days_since": (today - _date(lw)).days if lw else None})
        out.sort(key=lambda d: (-d["times_worn"], d["item"].id))
        return out

    def forgotten_items(self, days: int = 30) -> list[dict]:
        """`days` gündür (ya da hiç) giyilmemiş kıyafetler — en az `days` gündür gardıropta olanlar.

        Aksesuarlar ve 'Diğer' bölümü hariç. En uzun süredir giyilmeyen önce.
        """
        today = dt.date.today()
        out = []
        for s in self.item_stats(days=None):
            it = s["item"]
            if it.slot not in OUTFIT_SLOTS:
                continue
            owned_days = (today - _date(it.created_at)).days if it.created_at else days
            idle = s["days_since"] if s["days_since"] is not None else owned_days
            if idle >= days and owned_days >= days:
                out.append({**s, "idle_days": idle})
        out.sort(key=lambda d: -d["idle_days"])
        return out

    def summary(self, days: int = 30) -> dict:
        rows = self._wear_rows(days)
        outfits = Counter(r["outfit_id"] for r in rows)
        items = Counter(i for r in rows for i in json.loads(r["item_ids"]))
        top_outfit = None
        if outfits:
            oid, n = outfits.most_common(1)[0]
            ids = json.loads(self.db.query_one("SELECT item_ids FROM outfits WHERE id = ?", (oid,))["item_ids"])
            top_outfit = {"outfit_id": oid, "times": n, "items": self._items(ids)}
        n_fav = self.db.query_one("SELECT COUNT(*) AS n FROM favorites")["n"]
        most_worn = [(self.wardrobe.get(i), n) for i, n in items.most_common(5)]
        return {
            "days": days, "wears": len(rows), "unique_outfits": len(outfits),
            "repeat_rate": (1 - len(outfits) / len(rows)) if rows else 0.0,
            "favorites": n_fav,
            "most_worn": [(it, n) for it, n in most_worn if it is not None],
            "top_outfit": top_outfit if top_outfit and top_outfit["times"] > 1 else None,
        }
