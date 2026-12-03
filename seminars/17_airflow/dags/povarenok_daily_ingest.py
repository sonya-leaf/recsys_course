from datetime import timedelta

import pendulum
from airflow.decorators import dag, task

from povarenok_pipeline import config, fetch, save

SCHEDULE = "0 3 * * *"


@dag(
    dag_id="povarenok_daily_ingest",
    description="Свежие рецепты, сохранение в БД и общая статистика",
    schedule=SCHEDULE,
    start_date=pendulum.datetime(2026, 1, 1, tz="Europe/Moscow"),
    catchup=False,
    max_active_runs=1,
    dagrun_timeout=timedelta(hours=1),
    default_args={
        "owner": "recsys-course",
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
        "execution_timeout": timedelta(minutes=30),
    },
    tags=["povarenok", "recsys"],
)
def build_pipeline():
    @task(task_id="fetch")
    def fetch_task() -> None:
        fetch.fetch_to_json(limit=config.FETCH_LIMIT)

    @task(task_id="save")
    def save_task() -> None:
        save.save_to_database()

    fetch_task() >> save_task()


dag = build_pipeline()
