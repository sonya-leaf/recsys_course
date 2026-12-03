from typing import TypedDict


class Ingredient(TypedDict):
    name: str
    amount: str


class Recipe(TypedDict):
    recipe_id: int
    url: str
    name: str
    categories: list[str]
    ingredients: list[Ingredient]
    cooking_minutes: int | None
    servings: int | None
    calories: float | None


class NumericSummary(TypedDict):
    mean: float
    min: float
    max: float


class RecipeStats(TypedDict):
    n_recipes: int
    ingredients_per_recipe: NumericSummary | None
    top_ingredients: list[tuple[str, int]]
    top_categories: list[tuple[str, int]]
    cooking_minutes: NumericSummary | None
    calories: NumericSummary | None


class SaveResult(RecipeStats):
    new: int
    skipped: int
    total_in_db: int


class PipelineResult(TypedDict):
    fresh: RecipeStats
    total: SaveResult
