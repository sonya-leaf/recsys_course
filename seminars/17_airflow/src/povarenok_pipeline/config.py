import os
from pathlib import Path


def _positive_int(name: str, default: int) -> int:
    value = int(os.environ.get(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} должен быть положительным, получено: {value}")
    return value


def _non_negative_float(name: str, default: float) -> float:
    value = float(os.environ.get(name, str(default)))
    if value < 0:
        raise ValueError(f"{name} не может быть отрицательным, получено: {value}")
    return value


DATA_DIR = Path(
    os.environ.get("POVARENOK_DATA_DIR", str(Path.cwd() / "data"))
).resolve()

FETCH_LIMIT = _positive_int("POVARENOK_FETCH_LIMIT", 20)
LATEST_JSON = DATA_DIR / "latest_recipes.json"
DB_PATH = Path(os.environ.get("POVARENOK_DB", str(DATA_DIR / "recipes.db")))

BASE_URL = "https://www.povarenok.ru"

# Первая страница ленты — /recipes/, следующие — /recipes/~2/, /recipes/~3/.
LISTING_PAGE_1 = "/recipes/"
LISTING_PAGE_N = "/recipes/~{page}/"
MAX_LISTING_PAGES = _positive_int("POVARENOK_MAX_LISTING_PAGES", 50)

USER_AGENT = (
    "Mozilla/5.0 (recsys-course seminar-17; educational script; "
    "contact: recsys-course@example.com)"
)

REQUEST_DELAY_SECONDS = _non_negative_float("POVARENOK_REQUEST_DELAY_SECONDS", 0.5)
REQUEST_TIMEOUT_SECONDS = _positive_int("POVARENOK_REQUEST_TIMEOUT_SECONDS", 30)
