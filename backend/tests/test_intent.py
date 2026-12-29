import pytest

from rewind.search.intent import read_intent


@pytest.mark.parametrize(
    ("question", "event_type"),
    [
        ("when did someone leave a bag?", "object_left"),
        ("a suitcase was left behind", "object_left"),
        ("someone picks up the bag", "object_removed"),
        ("a person enters the room", "person_appeared"),
        # What something looks like is not an event.
        ("a person carrying a backpack", None),
        ("a purple bag", None),
        ("a person in a red shirt", None),
    ],
)
def test_question_to_event(question, event_type):
    assert read_intent(question).event_type == event_type


@pytest.mark.parametrize(
    ("question", "needed"),
    [
        ("what happened before the bag was left?", True),
        ("who came in after the bag was left?", True),
        ("when did someone leave a bag?", False),
        ("a red car", False),
    ],
)
def test_order_questions_go_to_the_agent(question, needed):
    assert read_intent(question).needs_agent is needed
