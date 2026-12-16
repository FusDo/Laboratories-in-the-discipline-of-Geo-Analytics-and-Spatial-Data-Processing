# syntax=docker/dockerfile:1
# Образ учебного стенда курса «Геоаналитика и обработка пространственных данных».
# Реконструкция по описанию в ЛР1 (шаги 3-5): оригинальный Dockerfile курса недоступен.
FROM quay.io/jupyter/minimal-notebook:2026-08-24

LABEL org.opencontainers.image.title="geoanalytics-lab" \
      org.opencontainers.image.description="Учебный стенд геоаналитики: JupyterLab + Python-геостек + DuckDB/PySAL" \
      org.opencontainers.image.authors="Учебный стенд курса геоаналитики" \
      org.opencontainers.image.version="2026"

# Системные пакеты: собираются от root, права возвращаются непривилегированному пользователю.
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        unzip \
        graphviz \
        libpq-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER ${NB_UID}

# Геостек из conda-forge: GDAL/GEOS/PROJ приходят согласованным набором.
COPY --chown=${NB_UID}:${NB_GID} environment.yml /tmp/environment.yml
RUN mamba env update -n base -f /tmp/environment.yml \
    && mamba clean --all -f -y \
    && fix-permissions "${CONDA_DIR}" \
    && fix-permissions "/home/${NB_USER}"

# PyPI-добор: только то, чего нет или что свежее в conda-forge.
COPY --chown=${NB_UID}:${NB_GID} requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Расширения DuckDB скачиваются на этапе сборки: лабораторные работают без сети.
# Каждое расширение ставится отдельной командой, сбой одного не отменяет остальные.
RUN for ext in "spatial" "httpfs" "iceberg" "h3 FROM community"; do \
        python -c "import duckdb; duckdb.connect().execute('INSTALL ${ext}')" \
            && echo "DuckDB extension OK: ${ext}" \
            || echo "DuckDB extension SKIPPED (нет сети?): ${ext}"; \
    done

# Точка монтирования именованного тома jupyter-home (/home/jovyan/.local).
# Каталог создаётся заранее и с правами jovyan: пустой именованный том наследует
# владельца каталога из образа, иначе Jupyter падает с PermissionError на .local/share.
RUN mkdir -p "/home/${NB_USER}/.local/share/jupyter" \
    && chown -R "${NB_UID}:${NB_GID}" "/home/${NB_USER}/.local"

# PROJ_NETWORK=OFF отключает подкачку сеток трансформаций из сети: преобразования
# координат детерминированы, результат не зависит от состояния кэша на хосте.
ENV JUPYTER_ENABLE_LAB=yes \
    PROJ_NETWORK=OFF \
    PROJ_DATA=/opt/conda/share/proj \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /home/jovyan/work
