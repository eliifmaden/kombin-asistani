# Kombin Asistanı web sitesi — herhangi bir Docker sunucusu için (Render'da render.yaml yeterlidir).
# Gizli değerler (Supabase anahtarları, Google istemci sırrı) imaja YAZILMAZ; barındırma panelinden
# ortam değişkeni olarak verilir (bkz. .env.example). Yapay zekâ modeli tarayıcıda çalışır: torch yok.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 KOMBIN_WEB_DATA=/tmp/kombin HOST=0.0.0.0 PORT=10000

RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements-web.txt .
RUN pip install -r requirements-web.txt

USER user
COPY --chown=user kombin ./kombin
EXPOSE 10000
CMD ["python", "-m", "kombin.web"]
