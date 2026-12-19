"""Kullanıcı verisinin saklanması (Aşama 8).

Her kullanıcının gardırobu kendi klasöründedir: `kombin.db` (SQLite) + `images/` + `secrets/`.
Bu, Colab'daki "Drive'daki klasör" düzeninin aynısıdır; kombin paketinin geri kalanı değişmez.

- LocalStore: klasör doğrudan diskte durur (bilgisayarda deneme, kendi sunucunuz).
- SupabaseStore: klasörün kalıcı kopyası Supabase Storage'da, **özel (private)** bir kovada
  `<kullanıcı-id>/...` altında durur. Sunucu açılışta veritabanını indirir; fotoğraflar açılışı bekletmez,
  istendikçe ve arka planda iner. Her değişiklikten sonra yalnızca değişen dosyalar yüklenir. Kovaya yalnızca sunucu (service key ile) erişir; tarayıcı erişemez.
  Ücretsiz barındırmalarda (ör. Hugging Face Spaces) disk kalıcı olmadığı için bu gereklidir.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from urllib.parse import quote

USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SKIP_SUFFIXES = (".tmp", "-journal", "-wal", "-shm")
MANIFEST = ".sync_manifest.json"
LAZY_PREFIX = "images/"        # açılışta beklenmeyen dosyalar
BACKGROUND_WORKERS = 3


def check_user_id(uid: str) -> str:
    if not isinstance(uid, str) or not USER_ID_RE.match(uid):
        raise ValueError("Geçersiz kullanıcı kimliği.")
    return uid


class LocalStore:
    """Veri doğrudan `root/users/<id>` altında; eşitleme gerekmez."""
    remote = False

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def user_dir(self, uid: str) -> Path:
        return self.root / "users" / check_user_id(uid)

    def work_copy(self, uid: str) -> Path | None:
        return None

    def pull(self, uid: str) -> None:
        self.user_dir(uid).mkdir(parents=True, exist_ok=True)

    def push(self, uid: str) -> int:
        return 0

    def fetch(self, uid: str, rel: str) -> None:
        pass                                   # dosyalar zaten diskte

    def fetch_rest(self, uid: str) -> None:
        pass

    def forget_pending(self, uid: str) -> None:
        pass

    def delete_all(self, uid: str) -> None:
        pass                                   # klasörü sunucu siler


class StorageError(RuntimeError):
    pass


def _requests_session():
    import requests
    return requests.Session()


class SupabaseStore:
    """Supabase Storage (REST API) ile eşitlenen yerel önbellek klasörü."""
    remote = True

    def __init__(self, url: str, service_key: str, bucket: str = "kombin",
                 cache_root: str | Path = "/tmp/kombin", session=None, timeout: int = 30):
        if not url or not service_key:
            raise ValueError("SUPABASE_URL ve SUPABASE_SERVICE_KEY gerekli.")
        self.base = url.rstrip("/") + "/storage/v1"
        self.bucket = bucket
        self.cache_root = Path(cache_root)
        self.session = session or _requests_session()
        self.timeout = timeout
        self._headers = {"Authorization": f"Bearer {service_key}", "apikey": service_key}
        self._locks: dict[str, threading.Lock] = {}
        self._pending: dict[str, set[str]] = {}              # henüz indirilmemiş fotoğraflar
        self._file_locks: dict[tuple, threading.Lock] = {}

    def __repr__(self) -> str:          # anahtar sızmasın
        return f"SupabaseStore(bucket={self.bucket!r})"

    # ------------------------------------------------------------- yollar
    def user_dir(self, uid: str) -> Path:
        return self.cache_root / "users" / check_user_id(uid)

    def work_copy(self, uid: str) -> Path:
        """SQLite üzerinde çalışılan dosya (kullanıcı klasörünün dışında; yalnızca yedeği yüklenir)."""
        p = self.cache_root / "work" / f"{check_user_id(uid)}.db"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _lock(self, uid: str) -> threading.Lock:
        return self._locks.setdefault(uid, threading.Lock())

    def _obj(self, path: str) -> str:
        return f"{self.base}/object/{self.bucket}/{quote(path)}"

    def _check(self, r, what: str):
        if r.status_code >= 400:
            raise StorageError(f"Supabase Storage {what} başarısız (HTTP {r.status_code}).")
        return r

    # ------------------------------------------------------------- uzak işlemler
    def _list(self, prefix: str) -> list[str]:
        """prefix altındaki tüm dosyaların yolları (alt klasörler dâhil)."""
        out, offset = [], 0
        while True:
            r = self._check(self.session.post(f"{self.base}/object/list/{self.bucket}", headers=self._headers,
                                              json={"prefix": prefix, "limit": 1000, "offset": offset},
                                              timeout=self.timeout), "listeleme")
            entries = r.json() or []
            for e in entries:
                full = f"{prefix}/{e['name']}"
                if e.get("id") is None:                  # klasör
                    out.extend(self._list(full))
                else:
                    out.append(full)
            if len(entries) < 1000:
                return out
            offset += 1000

    def _download(self, path: str) -> bytes:
        r = self._check(self.session.get(self._obj(path), headers=self._headers, timeout=self.timeout), "indirme")
        return r.content

    def _upload(self, path: str, data: bytes) -> None:
        headers = dict(self._headers, **{"x-upsert": "true", "Content-Type": "application/octet-stream"})
        self._check(self.session.post(self._obj(path), headers=headers, data=data, timeout=self.timeout), "yükleme")

    def _delete(self, paths: list[str]) -> None:
        if paths:
            self._check(self.session.delete(f"{self.base}/object/{self.bucket}", headers=self._headers,
                                            json={"prefixes": paths}, timeout=self.timeout), "silme")

    # ------------------------------------------------------------- eşitleme
    def _manifest_path(self, uid: str) -> Path:
        return self.cache_root / "manifests" / f"{uid}.json"

    def _scan(self, uid: str) -> dict[str, list]:
        root = self.user_dir(uid)
        out = {}
        for p in root.rglob("*"):
            if p.is_file() and not p.name.endswith(SKIP_SUFFIXES):
                st = p.stat()
                out[p.relative_to(root).as_posix()] = [st.st_size, st.st_mtime_ns]
        return out

    def _save_manifest(self, uid: str, manifest: dict) -> None:
        p = self._manifest_path(uid)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(manifest), encoding="utf-8")

    def pull(self, uid: str) -> int:
        """Kullanıcının uzak klasörünü hazırlar (sunucu bu kullanıcıyı ilk kez açarken). Fotoğraflar yalnızca
        listelenir; `fetch` / `fetch_rest` indirir. Uzaktaki dosya sayısı döner."""
        with self._lock(uid):
            root = self.user_dir(uid)
            root.mkdir(parents=True, exist_ok=True)
            n, pending = 0, set()
            for path in self._list(uid):
                rel = path[len(uid) + 1:]
                dst = root / rel
                if rel.startswith(LAZY_PREFIX):
                    n += 1
                    if not dst.is_file():                # fotoğraf dosyası hiç değişmez; varsa yeniden inmez
                        pending.add(rel)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(self._download(path))
                n += 1
            self._pending[uid] = pending
            self._save_manifest(uid, self._scan(uid))
            return n

    def fetch(self, uid: str, rel: str) -> None:
        """Bekleyen bir fotoğrafı indirir (zaten indiyse bir şey yapmaz). Bekleyen dosya manifestte yoktur; bu yüzden
        `push` onu "silinmiş" sanıp uzaktan kaldırmaz."""
        with self._lock(uid):
            file_lock = self._file_locks.setdefault((uid, rel), threading.Lock())
        with file_lock:                                  # aynı fotoğraf iki kez inmesin
            if rel not in self._pending.get(uid, ()):
                return
            try:
                data = self._download(f"{uid}/{rel}")
            except Exception:                            # geçici ağ hatası: bir kez daha dene
                data = self._download(f"{uid}/{rel}")
            with self._lock(uid):
                pending = self._pending.get(uid, set())
                if rel not in pending:                   # bu sırada hesap silindi
                    return
                dst = self.user_dir(uid) / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(dst)
                st = dst.stat()
                manifest = json.loads(self._manifest_path(uid).read_text(encoding="utf-8"))
                manifest[rel] = [st.st_size, st.st_mtime_ns]
                self._save_manifest(uid, manifest)
                pending.discard(rel)
                self._file_locks.pop((uid, rel), None)

    def fetch_rest(self, uid: str) -> None:
        """Kalan fotoğrafları arka planda indirir. İnemeyen fotoğraf ekranda istendiğinde yeniden denenir."""
        queue = sorted(self._pending.get(uid, ()))

        def work():
            while True:
                try:
                    rel = queue.pop()
                except IndexError:
                    return
                try:
                    self.fetch(uid, rel)
                except Exception:
                    pass
        for _ in range(min(BACKGROUND_WORKERS, len(queue))):
            threading.Thread(target=work, daemon=True).start()

    def forget_pending(self, uid: str) -> None:
        """Bekleyen indirmeleri iptal eder (hesap verisi silinirken dosya geri gelmesin)."""
        with self._lock(uid):
            self._pending.pop(uid, None)

    def push(self, uid: str) -> int:
        """Değişen / yeni dosyaları yükler, silinenleri uzaktan da siler. Yüklenen + silinen sayısı."""
        with self._lock(uid):
            try:
                old = json.loads(self._manifest_path(uid).read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                old = {}
            now = self._scan(uid)
            root = self.user_dir(uid)
            changed = [rel for rel, sig in now.items() if old.get(rel) != sig]
            removed = [rel for rel in old if rel not in now]
            for rel in changed:
                self._upload(f"{uid}/{rel}", (root / rel).read_bytes())
            self._delete([f"{uid}/{rel}" for rel in removed])
            self._save_manifest(uid, now)
            return len(changed) + len(removed)

    def delete_all(self, uid: str) -> None:
        """Kullanıcının Storage'daki tüm dosyalarını siler (hesap verisini silme)."""
        with self._lock(uid):
            paths = self._list(check_user_id(uid))
            for i in range(0, len(paths), 500):
                self._delete(paths[i:i + 500])
            self._manifest_path(uid).unlink(missing_ok=True)
