FROM python:3.11-slim
LABEL org.opencontainers.image.title="QCeNN-Laya" \
      org.opencontainers.image.description="QCeNN-Laya 1.0.0 research simulator runtime" \
      org.opencontainers.image.source="https://github.com/vtavakkoli/QCeNN-QML" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.licenses="LicenseRef-QCeNN-QML-NC-Commercial"
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.2'
COPY dist/*.whl /tmp/dist/
RUN python -m pip install /tmp/dist/*.whl && rm -rf /tmp/dist && qcenn-laya --version
RUN useradd --create-home --uid 10001 qcenn
USER qcenn
WORKDIR /work
ENTRYPOINT ["qcenn-laya"]
CMD ["--help"]
