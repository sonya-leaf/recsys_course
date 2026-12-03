import logging
from pathlib import Path

from . import artifacts, config, db, stats
from .models import SaveResult

LOG = logging.getLogger(__name__)


def save_to_database(
    *,
    input_path: Path | None = None,
    database_path: Path | None = None,
) -> SaveResult:
    recipes = artifacts.load_recipes(input_path or config.LATEST_JSON)

    with db.transaction(database_path) as connection:
        n_new, n_skipped = db.append_new_recipes(connection, recipes)
        all_recipes = db.load_recipes(connection)
        total_stats = stats.compute_stats(all_recipes)
        db.save_stats(
            connection,
            total_stats,
            n_recipes=len(all_recipes),
            n_new=n_new,
            n_skipped=n_skipped,
        )

    result: SaveResult = {
        **total_stats,
        "new": n_new,
        "skipped": n_skipped,
        "total_in_db": len(all_recipes),
    }
    LOG.info("Общая статистика: %s", result)
    return result
