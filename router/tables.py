"""Domain data the plans need: shops, search templates, brands, categories.

None of this is logic. A shop domain, the path of its own search page, the word a
user writes for a dryer — these are facts about the world that change without a
code change, so they live in `tables.json` next to this file and can be overridden
with ROUTER_TABLES. The code keeps only the behaviour.

A missing file is a deployment error, not a silent degradation: the loader raises
and the service does not start, which is exactly what should happen.
"""

from __future__ import annotations

import json
import os

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.json")
PATH = os.environ.get("ROUTER_TABLES", DEFAULT_PATH)


def load(path: str = PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("router tables must be a JSON object: %s" % path)
    return data


TABLES = load()

BRANDS = tuple(TABLES.get("brands") or ())
SHOPS = dict(TABLES.get("shops") or {})
SHOP_NAMES = dict(TABLES.get("shop_names") or {})
SHOP_SEARCH = dict(TABLES.get("shop_search") or {})
SHOP_PRIORITY = tuple(TABLES.get("shop_priority") or ())
JS_SHOPS = tuple(TABLES.get("js_shops") or ())
COMPARATORS = tuple(TABLES.get("comparators") or ())
BROWSER_SHOPS = tuple(TABLES.get("browser_shops") or ())
CATEGORIES = {name: tuple(words) for name, words in
              (TABLES.get("categories") or {}).items()}
# ISO 639-1 code -> English name. The classifier already reports the language of
# the question; the name is what a 1.7B follows reliably ("Write the answer in
# Italian" measured 3/3 in Italian, "answer in the language of the question" 0/3).
LANGUAGES = dict(TABLES.get("languages") or {})
# Example utterances per route, embedded once at startup: they describe how users
# write, so they change without a code change.
PROTOTYPES = {route: tuple(samples) for route, samples in
              (TABLES.get("prototypes") or {}).items()}
