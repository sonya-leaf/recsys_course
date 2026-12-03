from collections import Counter
from collections.abc import Sequence
from statistics import mean

from .models import NumericSummary, Recipe, RecipeStats


def _summary(values: Sequence[int | float]) -> NumericSummary | None:
    if not values:
        return None
    return {
        "mean": round(mean(values), 1),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def compute_stats(recipes: Sequence[Recipe]) -> RecipeStats:
    ingredient_counts = [len(recipe["ingredients"]) for recipe in recipes]

    ingredient_counter: Counter[str] = Counter()
    category_counter: Counter[str] = Counter()
    for recipe in recipes:
        ingredient_counter.update(
            ingredient["name"] for ingredient in recipe["ingredients"]
        )
        category_counter.update(recipe["categories"])

    cooking_minutes = [
        value
        for value in (recipe["cooking_minutes"] for recipe in recipes)
        if value is not None
    ]
    calories = [
        value
        for value in (recipe["calories"] for recipe in recipes)
        if value is not None
    ]

    return {
        "n_recipes": len(recipes),
        "ingredients_per_recipe": _summary(ingredient_counts),
        "top_ingredients": ingredient_counter.most_common(5),
        "top_categories": category_counter.most_common(5),
        "cooking_minutes": _summary(cooking_minutes),
        "calories": _summary(calories),
    }
