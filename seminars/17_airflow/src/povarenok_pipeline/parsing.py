import re
from typing import Any

from bs4 import BeautifulSoup

from .models import Ingredient, Recipe

PAGE_ENCODING = "windows-1251"
RECIPE_URL_RE = re.compile(r"/recipes/show/(\d+)/")
MINUTES_RE = re.compile(r"PT(?P<minutes>\d+)M")


def decode_page(raw: bytes) -> str:
    """Декодирует байты ответа сайта (он в windows-1251) в текст."""
    return raw.decode(PAGE_ENCODING, errors="replace")


def extract_new_recipe_urls(html: str, limit: int) -> list[tuple[int, str]]:
    """Извлекает уникальные ``(recipe_id, url)`` из карточек ленты."""
    soup = BeautifulSoup(html, "html.parser")
    items: list[tuple[int, str]] = []
    seen: set[int] = set()

    for anchor in soup.select("article.item-bl a[href]"):
        url = anchor.get("href", "").split("#")[0]
        match = RECIPE_URL_RE.search(url)
        if not match:
            continue
        recipe_id = int(match.group(1))
        if recipe_id in seen:
            continue
        seen.add(recipe_id)
        items.append((recipe_id, url))
        if len(items) >= limit:
            break
    return items


def _text(node: Any) -> str:
    return node.get_text(strip=True) if node else ""


def parse_recipe_page(html: str, url: str) -> Recipe:
    recipe_id_match = RECIPE_URL_RE.search(url)
    if recipe_id_match is None:
        raise ValueError(f"URL не похож на страницу рецепта: {url}")

    soup = BeautifulSoup(html, "html.parser")

    name_node = soup.find("h1", attrs={"itemprop": "name"}) or soup.find("h1")
    name = _text(name_node) or "unknown"

    categories = [
        _text(a) for a in soup.select('span[itemprop="recipeCategory"] a') if _text(a)
    ]

    ingredients: list[Ingredient] = []
    for li in soup.select('li[itemprop="recipeIngredient"]'):
        spans = li.find_all("span")
        if not spans:
            continue
        ingredients.append(
            {
                "name": _text(spans[0]),
                "amount": _text(spans[-1]) if len(spans) > 1 else "",
            }
        )

    time_node = soup.find("time", attrs={"itemprop": "totalTime"})
    cooking_minutes: int | None = None
    if time_node and time_node.get("datetime"):
        match = MINUTES_RE.search(time_node["datetime"])
        if match:
            cooking_minutes = int(match.group("minutes"))

    servings_node = soup.find(attrs={"itemprop": "recipeYield"})
    servings: int | None = None
    if servings_node:
        try:
            servings = int(float(_text(servings_node).split()[0]))
        except (ValueError, IndexError):
            servings = None

    calories_node = soup.find(attrs={"itemprop": "calories"})
    calories: float | None = None
    if calories_node:
        match = re.search(r"(\d+(?:[.,]\d+)?)", _text(calories_node))
        if match:
            calories = float(match.group(1).replace(",", "."))

    return {
        "recipe_id": int(recipe_id_match.group(1)),
        "url": url,
        "name": name,
        "categories": categories,
        "ingredients": ingredients,
        "cooking_minutes": cooking_minutes,
        "servings": servings,
        "calories": calories,
    }
