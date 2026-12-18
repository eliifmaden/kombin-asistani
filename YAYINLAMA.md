# Web sitesini yayına alma (Aşama 8)

Tamamı ücretsiz, kredi kartı gerektirmeyen dört hizmet kullanılır:

| Hizmet | Ne için | Ücretsiz katman notu |
|---|---|---|
| **Supabase** | e-posta ile giriş + kullanıcı verisinin kalıcı, özel saklanması (Storage) | 1 GB depolama; 1 hafta hiç kullanılmazsa proje duraklatılır (panelden tek tıkla açılır) |
| **Hugging Face (model deposu)** | yapay zekâ modelinin (96 MB) tarayıcılara indirildiği yer | herkese açık model depoları ücretsiz (yalnızca *Space* çalıştırmak ücretli) |
| **GitHub** | proje kodunun durduğu yer; Render siteyi buradan kurar | ücretsiz |
| **Render** | sitenin çalıştığı sunucu (512 MB bellek) | 15 dk ziyaret olmazsa uyur, ilk açılış ~1 dk; ayda 750 saat |

**Yapay zekâ nerede çalışıyor?** Fashion-CLIP'in fotoğraf kısmı kullanıcının telefonunda/bilgisayarında
(tarayıcıda, Transformers.js) çalışır; ilk kullanımda bir kez ~96 MB indirilir. Sunucuya fotoğrafla birlikte
yalnızca 512 sayılık vektörü gider; tür / desen / stil tahminini sunucu bu vektörle yapar. 50 gerçek
fotoğrafta tür tahmini asıl modelle 49/50 aynı (tek fark asıl modelin de kararsız olduğu bir fotoğraf).

> Hesapları siz açarsınız; şifre ve gizli anahtarları yalnızca ilgili sitelerin kendi panellerine girersiniz.
> Hiçbir gizli değer koda, bu depoya ya da sohbete yazılmaz.

Önce bilgisayarda yüklenecek dosyaları hazırlayın:

```
python tools/export_web_model.py      # dist/web_model  (tarayıcı modeli; torch + onnx gerekir)
python tools/make_upload.py           # dist/github     (proje dosyaları)
```

## 1. Supabase

1. [supabase.com](https://supabase.com) → proje (mevcut boş bir proje de olur).
2. **Storage → New bucket** → ad: `kombin` → **Public bucket kapalı** → Create. Erişim kuralı eklemeyin:
   kovaya yalnızca sunucu erişir.
3. **Authentication → Sign In / Providers → Email** açık olsun ("Confirm email" açık kalsın).
4. **Project Settings → API**: Project URL, `anon`/publishable anahtar ve `service_role`/secret anahtar
   Render'da girilecek (aşağıda).

## 2. Hugging Face model deposu

1. [huggingface.co/new](https://huggingface.co/new) → *Model name*: `fashion-clip-vision-onnx` → License: `mit`
   → **Public** → Create model.
2. **Files → Add file → Upload files** → `dist/web_model` klasörünün **içindekileri** sürükleyin
   (`onnx` klasörü dahil; `onnx/vision_model_quantized.onnx` ~96 MB) → Commit.
3. Depo adı (`<kullanıcı-adı>/fashion-clip-vision-onnx`) Render'da `KOMBIN_MODEL_ID` olur.

## 3. GitHub

1. [github.com/new](https://github.com/new) → ad: `kombin-asistani` → Public ya da Private (ikisi de olur; kodda
   gizli bilgi yok) → Create.
2. "uploading an existing file" bağlantısı → `dist/github` klasörünün **içindekileri** sürükleyin → Commit.

## 4. Render

1. [render.com](https://render.com) → GitHub ile giriş → **New → Blueprint** → `kombin-asistani` deposu.
   `render.yaml` her şeyi tanımlar (ücretsiz plan, başlatma komutu).
2. Render sizden şu değerleri ister (siz girersiniz):
   `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_KEY` (gizli), `KOMBIN_MODEL_ID`,
   `KOMBIN_PUBLIC_URL` (sitenin adresi, ör. `https://kombin-asistani.onrender.com`; adres belli olunca düzeltilebilir).
3. Site birkaç dakikada kurulur. Supabase → **Authentication → URL Configuration**: *Site URL* ve
   *Redirect URLs* = sitenin adresi (e-posta onay / şifre yenileme bağlantıları buraya döner).

## 5. Google Takvim (isteğe bağlı)

iCal gizli adresi için ek ayar gerekmez: her kullanıcı kendi adresini **Ayarlar → Takvim**'e yapıştırır.
"Google Takvim'e bağlan" düğmesi için Google Cloud Console → **Credentials → OAuth client ID → Web application**;
yönlendirme adresi `<site adresi>/api/calendar/google/callback`; Render'a `GOOGLE_CLIENT_ID` ve
`GOOGLE_CLIENT_SECRET` ekleyin. İzin ekranı "Testing" durumundayken yalnızca *Test users* listesindeki hesaplar bağlanabilir.

## 6. Deneme

1. Siteyi açın → **Yeni hesap oluştur** → e-postadaki onay bağlantısı → giriş.
2. Gardırop → fotoğraf seç (model ilk seferde iner) → Analiz et → türün tahmin edildiğini görün → Kaydet.
3. Bugün → Kombin öner → Bunu giydim → Geçmiş.
4. Render'da **Manual Deploy → Restart** sonrası verilerin durduğunu kontrol edin (Storage'dan geri gelir).
5. İkinci bir e-postayla hesap açıp ilk hesabın gardırobunu göremediğinizi doğrulayın.

## Güncelleme

Kodu değiştirdikten sonra `python tools/make_upload.py` → değişen dosyaları GitHub'a yeniden yükleyin; Render
kendini yeniden kurar. Kullanıcı verisi Supabase'de olduğu için etkilenmez.
