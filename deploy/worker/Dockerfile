FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 IMAGE2PPT_RENDER_BACKEND=auto
RUN apt-get update && apt-get install -y --no-install-recommends software-properties-common curl ca-certificates gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends python3.11 python3.11-venv nodejs libreoffice-impress libreoffice-writer poppler-utils fonts-noto-cjk fonts-wqy-zenhei libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python3.11 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH IMAGE2PPT_PYTHON=/opt/venv/bin/python
WORKDIR /app
COPY services/product/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt 'cryptography>=44,<47'
COPY . /app
EXPOSE 8775
CMD ["python", "services/product/run_native_worker.py"]
