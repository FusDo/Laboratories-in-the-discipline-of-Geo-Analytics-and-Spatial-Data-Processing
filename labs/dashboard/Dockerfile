# Образ дашборда ЛР8: тот же геостек, что в geoanalytics-lab:2026, плюс Streamlit/pydeck.
FROM geoanalytics-lab:2026
USER root
RUN mkdir -p /app && chown "${NB_UID}:${NB_GID}" /app
COPY --chown=${NB_UID}:${NB_GID} app.py data_prep.py requirements.txt /app/
COPY --chown=${NB_UID}:${NB_GID} .streamlit /app/.streamlit
USER ${NB_UID}
WORKDIR /app
ENV GEOLAB_DATA=/data \
    GEOLAB_OFFLINE=1 \
    DASH_H3_RES=8 \
    DASH_K_ANON=5 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=12 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--browser.gatherUsageStats=false"]
