import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from . import config
from .models import Recipe, RecipeStats

SCHEMA = """
CREATE TABLE IF NOT EXISTS recipes (
    recipe_id        INTEGER PRIMARY KEY,
    url              TEXT    NOT NULL UNIQUE,
    name             TEXT    NOT NULL,
    categories       TEXT    NOT NULL DEFAULT '[]',
    ingredients      TEXT    NOT NULL DEFAULT '[]',
    cooking_minutes  INTEGER,
    servings         INTEGER,
    calories         REAL,
    first_seen_at    TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS stats (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    computed_at     TEXT    NOT NULL DEFAULT (datetime('now')),
    n_recipes       INTEGER NOT NULL,
    n_new           INTEGER NOT NULL,
    n_skipped       INTEGER NOT NULL,
    stats_json      TEXT    NOT NULL
);
"""


def connect(database_path: Path | None = None) -> sqlite3.Connection:
    path = database_path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    connection.commit()
    return connection


@contextmanager
def transaction(database_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Открывает соединение и атомарно фиксирует или откатывает изменения."""
    connection = connect(database_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def append_new_recipes(
    connection: sqlite3.Connection,
    recipes: Iterable[Recipe],
) -> tuple[int, int]:
    """Возвращает количество добавленных и пропущенных рецептов."""
    rows = list(recipes)
    new_count = 0
    for recipe in rows:
        cursor = connection.execute(
            """
            INSERT INTO recipes
                (recipe_id, url, name, categories, ingredients,
                 cooking_minutes, servings, calories)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT DO NOTHING
            """,
            (
                recipe["recipe_id"],
                recipe["url"],
                recipe["name"],
                json.dumps(recipe.get("categories") or [], ensure_ascii=False),
                json.dumps(recipe.get("ingredients") or [], ensure_ascii=False),
                recipe.get("cooking_minutes"),
                recipe.get("servings"),
                recipe.get("calories"),
            ),
        )
        new_count += cursor.rowcount

    return new_count, len(rows) - new_count


def save_stats(
    connection: sqlite3.Connection,
    stats: RecipeStats,
    *,
    n_recipes: int,
    n_new: int,
    n_skipped: int,
) -> None:
    connection.execute(
        """
        INSERT INTO stats (n_recipes, n_new, n_skipped, stats_json)
        VALUES (?, ?, ?, ?)
        """,
        (
            n_recipes,
            n_new,
            n_skipped,
            json.dumps(stats, ensure_ascii=False, default=str),
        ),
    )


def load_recipes(connection: sqlite3.Connection) -> list[Recipe]:
    rows = connection.execute(
        """
        SELECT recipe_id, url, name, categories, ingredients,
               cooking_minutes, servings, calories
        FROM recipes
        ORDER BY recipe_id
        """
    ).fetchall()
    return [
        {
            "recipe_id": row["recipe_id"],
            "url": row["url"],
            "name": row["name"],
            "categories": json.loads(row["categories"]),
            "ingredients": json.loads(row["ingredients"]),
            "cooking_minutes": row["cooking_minutes"],
            "servings": row["servings"],
            "calories": row["calories"],
        }
        for row in rows
    ]
