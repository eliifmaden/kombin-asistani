"""Yayın için yüklenecek dosyaları hazırlar:

    python tools/make_upload.py

- dist/github/      → GitHub deposuna yüklenecek proje dosyaları (Render siteyi buradan kurar).
                      Klasörün İÇİNDEKİLERİ GitHub'daki "Add file → Upload files" sayfasına sürükleyin.
- dist/web_model/   → Hugging Face model deposuna yüklenecek tarayıcı modeli (tools/export_web_model.py üretir).

Önbellek, yerel veri, gizli dosyalar (.env) ve büyük ara dosyalar kopyalanmaz.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "github"
INCLUDE = ["kombin", "tests", "tools", "notebooks", "README.md", "PROJE_PLANI.md", "YAYINLAMA.md",
           "requirements-web.txt", "render.yaml", "Dockerfile", ".env.example", ".gitignore"]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".env", "*.db", "kombin_web_data")


def main() -> Path:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for name in INCLUDE:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, OUT / name, ignore=IGNORE)
        elif src.exists():
            shutil.copy2(src, OUT / name)
    files = [p for p in OUT.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files) / 1e6
    print(f"{OUT} hazır: {len(files)} dosya, {size:.1f} MB")
    model = ROOT / "dist" / "web_model"
    if model.exists():
        print(f"{model} (tarayıcı modeli) hazır.")
    else:
        print("Tarayıcı modeli yok: önce  python tools/export_web_model.py")
    return OUT


if __name__ == "__main__":
    main()
