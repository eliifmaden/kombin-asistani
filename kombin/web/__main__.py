"""Web sunucusunu başlatır.

    python -m kombin.web                 # http://127.0.0.1:8000
    PORT=7860 HOST=0.0.0.0 python -m kombin.web   # barındırma (ör. Hugging Face Spaces)
"""
import os

import uvicorn

from .server import create_app

if __name__ == "__main__":
    uvicorn.run(create_app(), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")),
                proxy_headers=True, forwarded_allow_ips="*")
