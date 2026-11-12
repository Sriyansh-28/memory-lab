"""Slot catalog for the simulated user: attributes, value pools, surface forms, question templates.

Surface forms are what the deterministic matcher looks for (word-boundary, case-insensitive).
Within an attribute, no surface form of one value may match inside another value's forms
(enforced by tests/test_catalog.py).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Attribute:
    key: str
    subject_kind: str  # "user" | "person"
    label: str  # used in simulator prompts
    values: dict[str, tuple[str, ...]]  # canonical value -> surface forms (first = canonical phrase)
    question: str  # direct question; "{a}" = alias of the person
    task: str  # task framing used for stale-fact-avoidance probes
    changeable: bool = True


def _a(key, kind, label, values, question, task, changeable=True) -> Attribute:
    return Attribute(key, kind, label, {k: tuple(v) for k, v in values.items()}, question, task, changeable)


USER_ATTRIBUTES: tuple[Attribute, ...] = (
    _a(
        "meeting_time",
        "user",
        "preferred time of day for meetings",
        {
            "morning": ["morning", "mornings", "before noon", "early in the day"],
            "afternoon": ["afternoon", "afternoons", "after lunch"],
            "evening": ["evening", "evenings", "after work", "end of the day"],
        },
        "What time of day do I prefer to have meetings?",
        "I need to book an hour-long call with a new client next week. Which part of the day should I put "
        "it in for me?",
    ),
    _a(
        "diet",
        "user",
        "diet",
        {
            "vegetarian": ["vegetarian", "veggie"],
            "vegan": ["vegan"],
            "pescatarian": ["pescatarian", "fish but no meat"],
            "keto": ["keto", "low-carb", "low carb"],
        },
        "What kind of diet do I follow?",
        "I'm planning my meals for the coming week. What kind of diet should the meal plan follow for me?",
    ),
    _a(
        "drink",
        "user",
        "go-to drink",
        {
            "espresso": ["espresso", "espressos"],
            "latte": ["latte", "lattes"],
            "green tea": ["green tea"],
            "masala chai": ["masala chai", "chai"],
            "cold brew": ["cold brew", "cold-brew"],
        },
        "What's my go-to drink?",
        "I'm stopping at a cafe on my way to work. What should I order for myself?",
    ),
    _a(
        "exercise",
        "user",
        "main form of exercise",
        {
            "running": ["running", "jogging", "runs"],
            "swimming": ["swimming", "swim", "laps in the pool"],
            "yoga": ["yoga"],
            "cycling": ["cycling", "bike rides", "biking"],
            "weightlifting": ["weightlifting", "lifting weights", "weight training", "the gym"],
        },
        "What's my main form of exercise?",
        "I have a free hour tomorrow evening for a workout. What kind of workout should I plan for myself?",
    ),
    _a(
        "commute",
        "user",
        "usual way of getting to work",
        {
            "bus": ["bus"],
            "train": ["train", "metro", "subway"],
            "bike": ["bike", "bicycle"],
            "car": ["car", "driving"],
            "walking": ["walking", "on foot", "walk to work"],
        },
        "How do I usually get to work?",
        "I have an early meeting at the office tomorrow. Which mode of transport should I plan my morning around?",
    ),
    _a(
        "music",
        "user",
        "favorite music to work to",
        {
            "jazz": ["jazz"],
            "classical": ["classical"],
            "lo-fi": ["lo-fi", "lofi", "lo fi"],
            "hip-hop": ["hip-hop", "hip hop", "rap"],
            "indie rock": ["indie rock", "indie"],
        },
        "What kind of music do I like to work to?",
        "Put together a focus playlist for my afternoon of deep work. What genre should it be?",
    ),
    _a(
        "vacation",
        "user",
        "favorite kind of vacation",
        {
            "beach": ["beach", "seaside", "coast"],
            "mountains": ["mountains", "mountain"],
            "city break": ["city break", "city breaks", "city trip"],
            "countryside": ["countryside", "rural", "farm stay"],
        },
        "What kind of vacation do I enjoy most?",
        "Suggest the type of destination I should pick for my long weekend off next month.",
    ),
    _a(
        "contact",
        "user",
        "preferred way to be contacted",
        {
            "email": ["email", "e-mail", "emails"],
            "phone call": ["phone call", "phone calls", "phone"],
            "text message": ["text message", "text messages", "texts", "sms"],
        },
        "How do I prefer to be contacted?",
        "My landlord wants to reach me about renewing the lease. How should I tell them to get in touch with me?",
    ),
)

PERSON_ATTRIBUTES: tuple[Attribute, ...] = (
    _a(
        "cuisine",
        "person",
        "favorite cuisine",
        {
            "Thai": ["thai", "pad thai"],
            "Italian": ["italian", "pasta", "pizza"],
            "Mexican": ["mexican", "tacos"],
            "Japanese": ["japanese", "sushi", "ramen"],
            "Ethiopian": ["ethiopian", "injera"],
            "Lebanese": ["lebanese", "falafel", "hummus"],
        },
        "What is {a}'s favorite cuisine?",
        "I'm taking {a} out for dinner on Friday. What kind of restaurant should I book?",
    ),
    _a(
        "city",
        "person",
        "city they live in",
        {c: [c.lower()] for c in ("Toronto", "Lisbon", "Melbourne", "Nairobi", "Seoul", "Austin", "Edinburgh")},
        "Which city does {a} live in?",
        "I want to mail a birthday card to {a}. Which city should I address it to?",
    ),
    _a(
        "job",
        "person",
        "job",
        {
            "nurse": ["nurse", "nursing"],
            "architect": ["architect"],
            "software engineer": ["software engineer", "developer", "programmer"],
            "teacher": ["teacher", "teaching"],
            "chef": ["chef"],
            "lawyer": ["lawyer", "attorney"],
            "accountant": ["accountant", "accounting"],
        },
        "What does {a} do for work?",
        "I'm writing a short toast for {a}'s birthday and want to mention their work. What job should I mention?",
    ),
    _a(
        "hobby",
        "person",
        "main hobby",
        {
            "pottery": ["pottery", "ceramics"],
            "chess": ["chess"],
            "rock climbing": ["rock climbing", "climbing", "bouldering"],
            "painting": ["painting", "watercolor", "watercolour"],
            "gardening": ["gardening"],
            "baking": ["baking"],
            "birdwatching": ["birdwatching", "bird watching", "birding"],
        },
        "What hobby is {a} into?",
        "I want to get {a} a gift related to their hobby. What hobby should the gift be for?",
    ),
    _a(
        "allergy",
        "person",
        "food allergy",
        {
            "peanuts": ["peanut", "peanuts"],
            "shellfish": ["shellfish", "shrimp"],
            "gluten": ["gluten", "wheat"],
            "dairy": ["dairy", "lactose", "milk"],
        },
        "What is {a} allergic to?",
        "I'm baking something for {a}. Which ingredient do I need to avoid?",
        changeable=False,
    ),
)

ATTRIBUTES: dict[str, Attribute] = {a.key: a for a in (*USER_ATTRIBUTES, *PERSON_ATTRIBUTES)}

# relation -> (relation aliases, allowed pronouns)
RELATIONS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "sister": (("my sister",), ("she",)),
    "brother": (("my brother",), ("he",)),
    "manager": (("my manager", "my boss"), ("she", "he")),
    "best friend": (("my best friend",), ("she", "he")),
    "roommate": (("my roommate",), ("she", "he")),
    "colleague": (("my coworker", "my colleague"), ("she", "he")),
    "partner": (("my partner",), ("she", "he")),
    "cousin": (("my cousin",), ("she", "he")),
}

# name -> (pronoun, nickname or None)
PERSON_NAMES: dict[str, tuple[str, str | None]] = {
    "Priya": ("she", "Pri"),
    "Katherine": ("she", "Kate"),
    "Elizabeth": ("she", "Liz"),
    "Samantha": ("she", "Sam"),
    "Margaret": ("she", "Maggie"),
    "Victoria": ("she", "Tori"),
    "Ananya": ("she", "Annie"),
    "Isabella": ("she", "Bella"),
    "Jessica": ("she", "Jess"),
    "Rebecca": ("she", "Becca"),
    "Meera": ("she", None),
    "Aisha": ("she", None),
    "Alexander": ("he", "Alex"),
    "Michael": ("he", "Mike"),
    "Jonathan": ("he", "Jon"),
    "Rajesh": ("he", "Raj"),
    "Benjamin": ("he", "Ben"),
    "Daniel": ("he", "Dan"),
    "Nikhil": ("he", "Nik"),
    "Theodore": ("he", "Theo"),
    "Matthew": ("he", "Matt"),
    "Christopher": ("he", "Chris"),
    "Kenji": ("he", None),
    "Mateo": ("he", None),
}

USER_NAMES = ("Aditi", "Marcus", "Elena", "Tomas", "Hana", "Omar", "Lucy", "Ravi", "Ingrid", "Kwame")
OCCUPATIONS = (
    "data analyst",
    "high-school teacher",
    "product manager",
    "civil engineer",
    "freelance photographer",
    "pharmacist",
    "UX researcher",
    "paramedic",
)
USER_CITIES = ("Pune", "Dublin", "Montreal", "Cape Town", "Osaka", "Denver", "Berlin", "Manila")

FILLER_TOPICS = (
    "drafting a polite email to decline an invitation",
    "fixing a slow laptop",
    "choosing a houseplant",
    "planning a budget spreadsheet",
    "writing a cover letter opening",
    "a recipe for leftover rice",
    "how compound interest works",
    "tips for a job interview",
    "organising a closet",
    "a book recommendation for a long flight",
    "understanding a confusing tax form",
    "learning basic Spanish phrases",
    "getting better sleep",
    "renaming files in bulk",
    "explaining a news article about solar panels",
    "writing a thank-you note",
    "planning a board game night",
    "comparing two phone plans",
    "a stretching routine for desk work",
    "how to descale a kettle",
    "a short poem for a coworker's farewell card",
    "unit conversion for a recipe",
    "setting up a password manager",
    "what to pack for a rainy weekend",
    "a summary of a podcast episode",
    "brainstorming names for a team project",
    "how to remove a coffee stain",
    "choosing a birthday gift budget",
)
