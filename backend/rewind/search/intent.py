"""Recognise questions that stored events can answer, using plain word rules.

Rules rather than a language model: they answer instantly, behave the same every time, and anyone
can read why a question was treated as it was. Wording they do not know falls back to frame search.
"""

import re
from dataclasses import dataclass

THING = (
    r"\b(bags?|backpacks?|rucksacks?|handbags?|suitcases?|luggage|baggage|packages?|parcels?|"
    r"box(es)?|objects?|items?|cases?|belongings|something|things?)\b"
)
LEAVE = (
    r"\b(leav(e|es|ing)|left|abandon\w*|drop(s|ped|ping)?|forg[eo]t\w*|unattended|dump(s|ed)?|"
    r"(put|puts|putting|set|sets|place|places|placed)\b.*\b(down|on|under|beside|near|by))\b"
)
TAKE = (
    r"\b(tak(e|es|en|ing)|took|pick(s|ed|ing)?\b.*\bup|grab\w*|steal\w*|stole\w*|remov\w*|"
    r"collect\w*|retriev\w*)\b"
)
ENTER = (
    r"\b(enter(s|ed|ing)?|arriv\w*|appear(s|ed|ing)?|(come|comes|came|coming|walk|walks|walked|"
    r"walking|go|goes|went)\s+(in|into|inside|through)|show(s|ed)?\s+up)\b"
)
GO = (
    r"\b(exit(s|ed|ing)?|leav(e|es|ing)|left|depart\w*|disappear\w*|"
    r"(walk|walks|walked|walking|go|goes|went)\s+(away|out|off))\b"
)
NOT_PEOPLE = (
    r"\b(cars?|vans?|trucks?|"
    r"bus(es)?|bikes?|bicycles?|motorcycles?|scooters?|dogs?|cats?|lights?)\b"
)
ORDER = (
    r"\b(before|after|afterwards|then|next|while|during|until|since|first|last|earlier|later|"
    r"follow(s|ed|ing)?|sequence|order|between|how\s+many|how\s+long|why)\b"
)


@dataclass(frozen=True)
class Intent:
    event_type: str | None
    # True when the answer depends on order or counting, which needs the agent.
    needs_agent: bool


def read_intent(question: str) -> Intent:
    q = question.lower()

    def has(pattern: str) -> bool:
        return re.search(pattern, q) is not None

    event = None
    if has(THING) and has(LEAVE):
        event = "object_left"
    elif has(THING) and has(TAKE):
        event = "object_removed"
    elif not has(NOT_PEOPLE):
        if has(ENTER):
            event = "person_appeared"
        elif has(GO):
            event = "person_gone"
    return Intent(event, has(ORDER))
