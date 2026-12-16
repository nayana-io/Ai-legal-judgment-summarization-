import pytest

from app.services.outcome import detect_outcome


@pytest.mark.parametrize(
    "text,expected",
    [
        ("The High Court dismissed the appeal. We allow this appeal and set aside the order. No costs.", "allowed"),
        ("The civil revision petition is allowed. The judgments of the courts below are set aside and the eviction petition is dismissed.", "allowed"),
        ("Accordingly, the appeal is partly allowed. The matter is remanded for a limited purpose.", "partly_allowed"),
        ("In the result, the writ petition stands dismissed.", "dismissed"),
        ("The petition filed by the accused was dismissed by the trial court. The appeal is allowed.", "allowed"),
        ("The matter is remanded to the trial court for fresh consideration.", "remanded"),
        ("The appeal is dismissed. The conviction is upheld.", "dismissed"),
        ("The accused is acquitted of all charges.", "acquitted"),
        ("The parties discussed settlement at length.", "unknown"),
    ],
)
def test_detect_outcome(text, expected):
    assert detect_outcome(text)[0] == expected


def test_returns_the_operative_sentence():
    out, sentence = detect_outcome("Some reasoning here. In the result, the appeal is dismissed with costs. Registry to comply.")
    assert out == "dismissed" and sentence == "In the result, the appeal is dismissed with costs."
