FROM apache/airflow:2.10.3-python3.11

USER root
RUN mkdir -p /opt/airflow/metadata /opt/airflow/logs \
    && chown -R airflow:0 /opt/airflow/metadata /opt/airflow/logs
USER airflow

COPY --chown=airflow:0 pyproject.toml /tmp/povarenok-pipeline/pyproject.toml
COPY --chown=airflow:0 src /tmp/povarenok-pipeline/src
RUN pip install --no-cache-dir /tmp/povarenok-pipeline

COPY --chown=airflow:0 dags /opt/airflow/dags
