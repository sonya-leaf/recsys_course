import logging
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
import truststore

from . import artifacts, config, parsing, stats
from .models import Recipe, RecipeStats

LOG = logging.getLogger(__name__)


def _build_session() -> requests.Session:
    """Использует системное хранилище сертификатов для старого сайта."""
    truststore.inject_into_ssl()
    session = requests.Session()
    session.headers.update({"User-Agent": config.USER_AGENT})
    return session


def _get(session: requests.Session, url: str) -> bytes:
    response = session.get(
        url,
        timeout=config.REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.content


def _listing_url(page: int) -> str:
    if page <= 1:
        return config.BASE_URL + config.LISTING_PAGE_1
    return config.BASE_URL + config.LISTING_PAGE_N.format(page=page)


def fetch_latest_recipes(
    limit: int = config.FETCH_LIMIT,
    *,
    session: requests.Session | None = None,
) -> list[Recipe]:
    """Скачивает и парсит ``limit`` последних рецептов с сайта.

    Одна страница ленты вмещает 15 рецептов, поэтому при ``limit > 15``
    ходим по страницам пагинации, пока не наберём нужное число.
    """
    if limit < 1:
        raise ValueError("limit должен быть положительным")

    recipes: list[Recipe] = []
    seen: set[int] = set()
    page = 1
    client = session or _build_session()
    close_session = session is None

    try:
        while len(recipes) < limit and page <= config.MAX_LISTING_PAGES:
            listing_html = parsing.decode_page(_get(client, _listing_url(page)))
            entries = [
                (recipe_id, urljoin(config.BASE_URL, url))
                for recipe_id, url in parsing.extract_new_recipe_urls(
                    listing_html,
                    limit=limit,
                )
                if recipe_id not in seen
            ]
            if not entries:
                break

            for recipe_id, url in entries:
                seen.add(recipe_id)
                try:
                    recipe_html = parsing.decode_page(_get(client, url))
                    recipe = parsing.parse_recipe_page(recipe_html, url)
                except (requests.RequestException, ValueError) as error:
                    LOG.warning("Не удалось обработать %s: %s", url, error)
                    continue

                recipes.append(recipe)
                if config.REQUEST_DELAY_SECONDS > 0:
                    time.sleep(config.REQUEST_DELAY_SECONDS)
                if len(recipes) >= limit:
                    break
            page += 1
    finally:
        if close_session:
            client.close()

    if len(recipes) < limit:
        LOG.warning("Запрошено %d рецептов, собрано %d", limit, len(recipes))
    return recipes


def fetch_to_json(
    limit: int = config.FETCH_LIMIT,
    *,
    output_path: Path | None = None,
    session: requests.Session | None = None,
) -> RecipeStats:
    recipes = fetch_latest_recipes(limit=limit, session=session)
    if not recipes:
        raise RuntimeError("Не удалось скачать ни одного рецепта")
    fresh_stats = stats.compute_stats(recipes)
    destination = output_path or config.LATEST_JSON
    artifacts.save_recipes(destination, recipes)
    LOG.info("Статистика свежей выборки: %s; JSON: %s", fresh_stats, destination)
    return fresh_stats


if __name__ == "__main__":
    print(fetch_to_json())
