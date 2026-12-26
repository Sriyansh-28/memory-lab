"""Generic predicate vocabulary and cardinality rules for the graph memory system.

This vocabulary is shared by Python (`research`) and TypeScript (`web/lib/graph.ts`).
Single-valued predicates supersede prior active facts on the same (subject, predicate) when
a new object is asserted; multi-valued predicates accumulate unless explicitly negated.
Predicates outside this vocabulary are multi-valued: wrongly keeping two values is recoverable,
wrongly discarding one is not. The extractor retracts replaced values with `negated=true`.
"""

from __future__ import annotations

from typing import Literal

PREDICATE_CARDINALITY: dict[str, Literal["single", "multi"]] = {
    "prefers_meeting_time": "single",
    "follows_diet": "single",
    "prefers_drink": "single",
    "main_exercise": "single",
    "commute_mode": "single",
    "work_music": "single",
    "prefers_vacation": "single",
    "prefers_contact": "single",
    "favorite_cuisine": "single",
    "lives_in": "single",
    "works_as": "single",
    "main_hobby": "single",
    "allergic_to": "multi",
    "likes": "multi",
    "dislikes": "multi",
}

PREDICATE_SYNONYMS: dict[str, str] = {
    "meeting_time": "prefers_meeting_time",
    "meeting_time_preference": "prefers_meeting_time",
    "preferred_meeting_time": "prefers_meeting_time",
    "diet": "follows_diet",
    "dietary_preference": "follows_diet",
    "drink": "prefers_drink",
    "go_to_drink": "prefers_drink",
    "favorite_drink": "prefers_drink",
    "beverage": "prefers_drink",
    "exercise": "main_exercise",
    "workout": "main_exercise",
    "fitness": "main_exercise",
    "commute": "commute_mode",
    "transport": "commute_mode",
    "transportation": "commute_mode",
    "music": "work_music",
    "focus_music": "work_music",
    "favorite_music": "work_music",
    "vacation": "prefers_vacation",
    "holiday": "prefers_vacation",
    "contact": "prefers_contact",
    "contact_method": "prefers_contact",
    "communication_channel": "prefers_contact",
    "cuisine": "favorite_cuisine",
    "food": "favorite_cuisine",
    "city": "lives_in",
    "location": "lives_in",
    "residence": "lives_in",
    "job": "works_as",
    "occupation": "works_as",
    "profession": "works_as",
    "role": "works_as",
    "hobby": "main_hobby",
    "pastime": "main_hobby",
    "allergy": "allergic_to",
    "food_allergy": "allergic_to",
}


def canonical_predicate(raw: str) -> str:
    key = raw.strip().lower().replace(" ", "_").replace("-", "_")
    return PREDICATE_SYNONYMS.get(key, key)


def cardinality_of(predicate: str) -> Literal["single", "multi"]:
    return PREDICATE_CARDINALITY.get(canonical_predicate(predicate), "multi")
