import json

from .. import config, fetch, save
from ..models import PipelineResult


def run_once(limit: int = config.FETCH_LIMIT) -> PipelineResult:
    fresh_stats = fetch.fetch_to_json(limit=limit)
    total_stats = save.save_to_database()
    return {"fresh": fresh_stats, "total": total_stats}


def main() -> None:
    result = run_once()
    total = result["total"]
    print(
        f"Скачано: {result['fresh']['n_recipes']} | новых: {total['new']} | "
        f"пропущено: {total['skipped']} | всего в БД: {total['total_in_db']}"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
