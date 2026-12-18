"""Web sitesi için Fashion-CLIP'i hazırlar (Aşama 8):

1. Etiket metin vektörlerini `kombin/data/fashion_clip_labels.npz` dosyasına yazar (sunucu modelsiz tahmin yapar).
2. Modelin yalnızca görüntü kısmını ONNX'e çevirir ve 8 bit'e küçültür → dist/web_model/
   (Transformers.js düzeni: config.json, preprocessor_config.json, onnx/vision_model*.onnx).
   Bu klasör Hugging Face'te herkese açık bir *model* deposuna yüklenir; tarayıcı modeli oradan indirir.
3. İsteğe bağlı: verilen fotoğraf klasöründe torch ile ONNX sonuçlarını karşılaştırır.

    python tools/export_web_model.py [--photos KLASÖR]

Gerekenler: torch, transformers, onnx, onnxruntime, onnxscript.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "dist" / "web_model"                       # Hugging Face model deposuna yüklenecek klasör
FP32 = ROOT / "dist" / "vision_model_fp32.onnx"         # ara dosya (yüklenmez)
Q8 = OUT / "onnx" / "vision_model_quantized.onnx"       # Transformers.js dtype "q8"


def export(tagger) -> Path:
    import torch

    class Vision(torch.nn.Module):
        def __init__(self, clip):
            super().__init__()
            self.vision, self.proj = clip.vision_model, clip.visual_projection

        def forward(self, pixel_values):
            return self.proj(self.vision(pixel_values=pixel_values).pooler_output)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "onnx").mkdir(parents=True)
    model = Vision(tagger.model.float().cpu().eval())
    FP32.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, (dummy,), str(FP32), input_names=["pixel_values"], output_names=["image_embeds"],
                      dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
                      opset_version=18, dynamo=False)

    # Yalnızca matris çarpımları, kanal başına 8 bit: 352 MB → 96 MB. 50 gerçek fotoğrafta tür 49/50 aynı
    # (tek fark asıl modelin de kararsız olduğu bir fotoğraf), vektör benzerliği ort. 0.987. Tüm katmanları
    # küçültmek (89 MB) 46/50'ye düşürüyor.
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(FP32), str(Q8), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul"])

    tagger.model.config.save_pretrained(OUT)
    tagger.processor.image_processor.save_pretrained(OUT)
    (OUT / "README.md").write_text(
        "---\nlicense: mit\nlibrary_name: transformers.js\nbase_model: patrickjohncyh/fashion-clip\n"
        "pipeline_tag: image-feature-extraction\n---\n\n"
        "Fashion-CLIP'in (patrickjohncyh/fashion-clip, MIT) yalnızca görüntü kodlayıcısı, ONNX biçiminde "
        "(8 bit, yalnızca matris çarpımları). Kombin Asistanı web sitesi bunu Transformers.js ile tarayıcıda çalıştırır.\n",
        encoding="utf-8")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(OUT).as_posix():40s} {p.stat().st_size / 1e6:8.1f} MB")
    return OUT


def compare(tagger, index, photos: Path) -> None:
    import onnxruntime as ort
    from kombin.wardrobe import load_image

    files = sorted(p for p in photos.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".heic"})
    sess = {n: ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]) for n, f in (("fp32", FP32), ("q8", Q8))}
    agree = {n: 0 for n in sess}
    cos = {n: [] for n in sess}
    for f in files:
        img = load_image(f.read_bytes())
        ref = tagger.embed_image(img)
        ref_cat = index.analyze_embedding(ref)["category"]
        px = tagger.processor(images=[img.convert("RGB")], return_tensors="np")["pixel_values"].astype(np.float32)
        for n, s in sess.items():
            e = s.run(None, {"pixel_values": px})[0][0]
            e = e / np.linalg.norm(e)
            cos[n].append(float(e @ ref))
            agree[n] += index.analyze_embedding(e)["category"] == ref_cat
    print(f"\n{len(files)} fotoğraf:")
    for n in sess:
        print(f"  {n:5s} tür aynı: {agree[n]}/{len(files)}   vektör benzerliği: "
              f"ort {np.mean(cos[n]):.4f}, en düşük {np.min(cos[n]):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=Path, help="karşılaştırma için fotoğraf klasörü")
    ap.add_argument("--labels-only", action="store_true")
    args = ap.parse_args()

    from kombin.vision import ClothingTagger, LabelIndex
    tagger = ClothingTagger("patrickjohncyh/fashion-clip", device="cpu")
    path = tagger.index.save()
    index = LabelIndex.load(path)
    print(f"Etiket vektörleri: {path} ({path.stat().st_size / 1e3:.0f} KB, "
          f"{sum(len(g[1]) for g in index.groups.values())} alt tür)")
    if args.labels_only:
        return
    export(tagger)
    if args.photos:
        compare(tagger, index, args.photos)
    print(json.dumps({"çıktı": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
