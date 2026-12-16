FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# Tesseract (OCR for scanned PDFs) with English and the main Indian-language packs
RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-hin tesseract-ocr-kan tesseract-ocr-tam tesseract-ocr-tel tesseract-ocr-mar \
      tesseract-ocr-ben tesseract-ocr-guj tesseract-ocr-mal tesseract-ocr-pan libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-ml.txt ./

# INSTALL_ML=true adds sentence-transformers, FAISS, IndicTrans2 toolkit, ROUGE/BERTScore, spaCy ...
# (about 3 GB with the CPU build of torch). Use INSTALL_ML=false for a small image in "hashing" demo mode.
ARG INSTALL_ML=true
RUN pip install -r requirements.txt \
 && if [ "$INSTALL_ML" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/* \
      && pip install torch --index-url https://download.pytorch.org/whl/cpu \
      && pip install -r requirements-ml.txt; \
    fi

COPY . .
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
