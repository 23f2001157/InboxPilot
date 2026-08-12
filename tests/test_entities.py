"""Entity extraction (Section V-B) — precision-focused rule heuristics."""

from __future__ import annotations

from inboxpilot.nlp.entities import extract_entities


def _values(text, kind=None):
    ents = extract_entities(text)
    if kind:
        ents = [e for e in ents if e.kind == kind]
    return [e.value for e in ents]


def test_extracts_email():
    assert _values("Mail me at sarah@college.edu please.", "email") == ["sarah@college.edu"]


def test_salutation_name():
    assert "Meera Krishnan" in _values("Dear Prof. Meera Krishnan,\nPlease review.", "name")


def test_signoff_name():
    assert "Rohan" in _values("Let me know.\n\nRohan", "name")


def test_org_with_hint():
    vals = _values("Kindly upload it to the placement portal.\n\nPlacement Cell", "org")
    assert any("Placement Cell" in v for v in vals)


def test_acronym_org():
    assert "TCS" in _values("TCS will conduct its drive on Friday.", "org")


def test_camelcase_company():
    assert "TechNova" in _values("Interview slot with TechNova.", "org")


def test_time_acronym_not_an_org():
    vals = _values("Meeting at 2 PM on Wednesday.", "org")
    assert "PM" not in vals


def test_sentence_start_words_not_names():
    names = _values("The department will announce results. Please wait.", "name")
    assert names == [] or not any(n.startswith(("The", "Please")) for n in names)


def test_spurious_id_not_org():
    vals = _values("Any update on the ID card collection?", "org")
    assert "ID" not in vals
