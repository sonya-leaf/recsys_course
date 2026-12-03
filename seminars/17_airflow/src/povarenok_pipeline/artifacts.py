import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

from .models import Recipe

RECIPE_FIELDS = {
    "recipe_id",
    "url",
    "name",
    "categories",
    "ingredients",
    "cooking_minutes",
    "servings",
    "calories",
}


def save_recipes(path: Path, recipes: Sequence[Recipe]) -> None:
    """Атомарно заменяет JSON, не оставляя частично записанный файл."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            json.dump(recipes, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary_path = Path(temporary.name)

        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_recipes(path: Path) -> list[Recipe]:
    """Читает JSON и проверяет наличие обязательных полей."""
    if not path.exists():
        raise FileNotFoundError(f"Нет файла {path}. Сначала выполни задачу fetch.")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError(f"Ожидался JSON-массив рецептов в {path}")

    for index, recipe in enumerate(payload):
        if not isinstance(recipe, dict):
            raise TypeError(f"Рецепт #{index} в {path} должен быть JSON-объектом")
        missing_fields = RECIPE_FIELDS - recipe.keys()
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise ValueError(f"В рецепте #{index} отсутствуют поля: {missing}")

    return cast(list[Recipe], payload)
