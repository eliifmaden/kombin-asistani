"""Görüntü analizi: CLIP ile sıfır-atış (zero-shot) kıyafet sınıflandırma.

CLIP, görüntüleri ve metinleri aynı vektör uzayına yerleştirir. "a photo of blue
jeans" metninin vektörü ile kot fotoğrafının vektörü birbirine yakındır. Böylece
hiç etiketli veriyle eğitim yapmadan tür / desen / stil tahmini yapılabilir.

Varsayılan model Fashion-CLIP'tir (moda ürün görselleriyle ince ayarlanmış CLIP).
İndirilemezse genel amaçlı OpenAI CLIP modeline geçilir.

İki parça:
- `LabelIndex` — etiket (tür / desen / stil) metin vektörleri + görüntü vektöründen tahmin. Yalnızca numpy;
  dosyaya kaydedilip yüklenebilir. Web sitesi bunu kullanır: görüntü vektörünü kullanıcının tarayıcısı
  hesaplar (Aşama 8), sunucu modelsiz tahmin yapar.
- `ClothingTagger` — modelin tamamı (torch): görüntü vektörünü hesaplar ve `LabelIndex` ile tahmin eder (Colab).

Görüntü vektörü (embedding) veritabanına da kaydedilir; "beğendiğin parçalara benzeyenler" gibi öğrenme için kullanılır.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .garments import DETAIL_PROMPTS
from .taxonomy import CATEGORIES, PATTERNS, STYLES, prompt_variants

DEFAULT_MODELS = ("patrickjohncyh/fashion-clip", "openai/clip-vit-base-patch32")
TEMPLATES = ("a photo of {}", "a product photo of {}", "{} laid flat on a bed")
LOW_CONFIDENCE = 0.35  # bunun altındaki tür tahminlerinde kullanıcıya sorulur
LABELS_FILE = Path(__file__).parent / "data" / "fashion_clip_labels.npz"
GROUPS = ("cat", "pat", "sty")


def _as_tensor(out, kind: str):
    """transformers sürümleri arasında get_*_features dönüş tipi farklı olabiliyor."""
    import torch
    if isinstance(out, torch.Tensor):
        return out
    for attr in (f"{kind}_embeds", "pooler_output"):
        val = getattr(out, attr, None)
        if val is not None:
            return val
    raise TypeError(f"Beklenmeyen model çıktısı: {type(out)}")


def label_prompts() -> dict[str, dict[str, tuple]]:
    return {"cat": {k: c.prompts for k, c in CATEGORIES.items() if c.prompts},
            "pat": {k: v[1] for k, v in PATTERNS.items()},
            "sty": {k: v[1] for k, v in STYLES.items()},
            **DETAIL_PROMPTS}                # kesim, boy, kalıp, kumaş (garments.py)


class LabelIndex:
    """Etiket vektörleri ve görüntü vektöründen tür / desen / stil tahmini (yalnızca numpy).

    groups[g] = (etiket anahtarları, alt tür vektörleri [V, D], alt tür → etiket sırası [V]);
    variant_info[g][i] = (alt tür metni, ipuçları) — ör. ("a knit sweater dress", {"warmth": 3}).
    """

    def __init__(self, groups: dict, variant_info: dict, logit_scale: float, model_name: str = ""):
        self.groups = groups
        self.variant_info = variant_info
        self.logit_scale = float(logit_scale)
        self.model_name = model_name
        self.dim = int(groups["cat"][1].shape[1])

    # ------------------------------------------------------------------ kayıt
    def save(self, path=LABELS_FILE) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays, meta = {}, {"logit_scale": self.logit_scale, "model_name": self.model_name, "groups": {}}
        for g, (keys, emb, owner) in self.groups.items():
            arrays[f"{g}_emb"] = emb.astype(np.float32)
            arrays[f"{g}_owner"] = owner.astype(np.int32)
            meta["groups"][g] = {"keys": list(keys), "variants": [list(v) for v in self.variant_info[g]]}
        np.savez_compressed(path, meta=np.array(json.dumps(meta, ensure_ascii=False)), **arrays)
        return path

    @classmethod
    def load(cls, path=LABELS_FILE) -> "LabelIndex":
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            groups, info = {}, {}
            for g, m in meta["groups"].items():
                groups[g] = (list(m["keys"]), z[f"{g}_emb"].astype(np.float32), z[f"{g}_owner"].astype(np.int64))
                info[g] = [(t, dict(h)) for t, h in m["variants"]]
        return cls(groups, info, meta["logit_scale"], meta.get("model_name", ""))

    # ------------------------------------------------------------------ tahmin
    def _probs(self, img_emb: np.ndarray, g: str) -> np.ndarray:
        """Etiket olasılıkları: her etiketin puanı en iyi eşleşen alt türünün puanıdır."""
        keys, emb, owner = self.groups[g]
        sims = self.logit_scale * (emb @ img_emb)
        logits = np.full(len(keys), -np.inf)
        np.maximum.at(logits, owner, sims)
        logits -= logits.max()
        p = np.exp(logits)
        return p / p.sum()

    def subset_probs(self, img_emb: np.ndarray, g: str, keys=None) -> dict[str, float]:
        """Yalnızca verilen etiketler arasındaki olasılıklar (ör. bir pantolonun olabileceği kesimler)."""
        all_keys, emb, owner = self.groups[g]
        sims = self.logit_scale * (emb @ img_emb)
        logits = {k: float(sims[owner == i].max()) for i, k in enumerate(all_keys) if keys is None or k in keys}
        top = max(logits.values())
        exp = {k: float(np.exp(v - top)) for k, v in logits.items()}
        total = sum(exp.values())
        return {k: v / total for k, v in exp.items()}

    def _best_variant(self, img_emb: np.ndarray, label_index: int) -> tuple[str, dict]:
        """Seçilen türün en iyi eşleşen alt türü ve ipuçları (kalınlık/resmiyet)."""
        keys, emb, owner = self.groups["cat"]
        idx = np.flatnonzero(owner == label_index)
        best = int(idx[np.argmax(emb[idx] @ img_emb)])
        return self.variant_info["cat"][best]

    def normalize(self, emb) -> np.ndarray:
        """Dışarıdan (ör. tarayıcıdan) gelen vektörü doğrular ve birim uzunluğa getirir."""
        v = np.asarray(emb, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v)) if v.size else 0.0
        if v.size != self.dim or not np.isfinite(v).all() or n < 1e-6:
            raise ValueError("Geçersiz görüntü vektörü")
        return v / n

    def analyze_embedding(self, emb) -> dict:
        emb = self.normalize(emb)
        cat_p, pat_p, sty_p = (self._probs(emb, g) for g in GROUPS)
        cat_keys, pat_keys, sty_keys = (self.groups[g][0] for g in GROUPS)

        order = np.argsort(-cat_p)
        top3 = [(cat_keys[i], float(cat_p[i])) for i in order[:3]]
        sty_order = np.argsort(-sty_p)
        styles = [sty_keys[i] for i in sty_order[:2] if sty_p[i] >= 0.2] or [sty_keys[sty_order[0]]]
        pi = int(np.argmax(pat_p))
        subtype, hints = self._best_variant(emb, int(order[0]))
        return {
            "category": top3[0][0],
            "category_conf": top3[0][1],
            "category_top3": top3,
            "category_uncertain": top3[0][1] < LOW_CONFIDENCE,
            "subtype": subtype,              # ör. "a knit sweater dress"
            "subtype_hints": hints,          # ör. {"warmth": 3, "formality": 3}
            "pattern": pat_keys[pi],
            "pattern_conf": float(pat_p[pi]),
            "styles": styles,
            "style_probs": {k: float(sty_p[i]) for i, k in enumerate(sty_keys)},
            "embedding": emb,
        }


class EmbeddingTagger:
    """Modelsiz etiketleyici: görüntü vektörü dışarıdan (tarayıcıdan) gelir."""

    def __init__(self, index: LabelIndex | None = None):
        self.index = index or LabelIndex.load()
        self.model_name = self.index.model_name

    def analyze_embedding(self, emb) -> dict:
        return self.index.analyze_embedding(emb)


class ClothingTagger:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        last_err = None
        for name in ([model_name] if model_name else DEFAULT_MODELS):
            try:
                self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
                self.processor = CLIPProcessor.from_pretrained(name)
                self.model_name = name
                break
            except Exception as e:  # ağ / model bulunamadı
                last_err = e
        else:
            raise RuntimeError(f"CLIP modeli yüklenemedi: {last_err}")
        self.logit_scale = float(self.model.logit_scale.exp().item())

        # Metin vektörleri bir kez hesaplanır (her alt tür için şablon ortalaması)
        groups, info = {}, {}
        for g, prompts in label_prompts().items():
            groups[g], info[g] = self._label_embeddings(prompts)
        self.index = LabelIndex(groups, info, self.logit_scale, self.model_name)
        if not LABELS_FILE.exists():        # Colab: kesim / kumaş tanıma (garments.py) aynı vektörleri dosyadan okur
            self.index.save()

    # ------------------------------------------------------------------ vektörler
    def _encode_text(self, texts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True,
                                    max_length=77).to(self.device)
            feats = _as_tensor(self.model.get_text_features(**inputs), "text")
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.float().cpu().numpy()

    def _label_embeddings(self, label_prompts: dict[str, tuple]):
        """Her alt tür (tarif) için bir vektör + hangi etikete ait olduğu."""
        keys, embs, owner, info = [], [], [], []
        for li, (key, prompts) in enumerate(label_prompts.items()):
            keys.append(key)
            for text, hints in prompt_variants(prompts):
                e = self._encode_text([t.format(text) for t in TEMPLATES]).mean(0)
                embs.append(e / np.linalg.norm(e))
                owner.append(li)
                info.append((text, dict(hints)))
        return (keys, np.stack(embs), np.array(owner)), info

    def embed_image(self, img) -> np.ndarray:
        with self.torch.no_grad():
            inputs = self.processor(images=[img.convert("RGB")], return_tensors="pt").to(self.device)
            feats = _as_tensor(self.model.get_image_features(**inputs), "image")
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.float().cpu().numpy()[0]

    # ------------------------------------------------------------------ analiz
    def analyze_embedding(self, emb) -> dict:
        return self.index.analyze_embedding(emb)

    def analyze(self, img) -> dict:
        return self.index.analyze_embedding(self.embed_image(img))
