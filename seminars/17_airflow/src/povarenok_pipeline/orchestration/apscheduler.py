import json
import logging
from argparse import ArgumentParser, Namespace

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.base import BaseTrigger
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from . import local

LOG = logging.getLogger("povarenok-job")
TIMEZONE = "Europe/Moscow"


def run_job() -> None:
    stats = local.run_once()
    LOG.info("Прогон: %s", json.dumps(stats, ensure_ascii=False))


def build_scheduler(trigger: BaseTrigger | None = None) -> BlockingScheduler:
    scheduler = BlockingScheduler(timezone=TIMEZONE)
    scheduler.add_job(
        run_job,
        trigger or CronTrigger(hour=3, minute=0, timezone=TIMEZONE),
        id="povarenok_daily_ingest",
        replace_existing=True,
        max_instances=1,  # не запускать новую итерацию, пока идёт предыдущая
        coalesce=True,  # пропущенные запуски не нагонять пачкой
        misfire_grace_time=15 * 60,
    )
    return scheduler


def parse_args() -> Namespace:
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="выполнить один раз и выйти")
    mode.add_argument(
        "--interval-minutes",
        type=int,
        metavar="N",
        help="для демонстрации запускать каждые N минут вместо cron",
    )
    parser.add_argument(
        "--run-now",
        action="store_true",
        help="выполнить один раз перед запуском планировщика",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args()

    if args.once:
        run_job()
        return
    if args.interval_minutes is not None and args.interval_minutes < 1:
        raise SystemExit("--interval-minutes должен быть положительным")
    if args.run_now:
        run_job()

    trigger = (
        IntervalTrigger(minutes=args.interval_minutes, timezone=TIMEZONE)
        if args.interval_minutes is not None
        else None
    )
    try:
        build_scheduler(trigger).start()
    except (KeyboardInterrupt, SystemExit):
        LOG.info("Планировщик остановлен")


if __name__ == "__main__":
    main()
