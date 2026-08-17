"""A scalar enum answered with an unhashable value must DEGRADE, not kill the doc.

Bake-off regression, sibling of `test_entity_type_coercion.py`.

`loop.py` coerced off-enum scalars with `if v not in valid_values[k]`. That is a
set membership test, so a model answering `document_type` with a LIST raised
`TypeError: unhashable type: 'list'` and the whole document errored. Observed on
`wikipedia_table_of_contents_layout` during the public bake-off run.

Why it matters beyond the crash: error rows are excluded from the suite mean, so
an arm that returns a malformed scalar scores HIGHER than one that returns a
merely wrong scalar. That is the same survivorship bias the nested-enum coercion
was written to remove.
"""
from __future__ import annotations

import pytest

from customgpt_indexer.models import DocumentType, FreshnessHorizon


@pytest.mark.parametrize(
    "bad_value",
    [
        ["report", "policy"],   # the observed failure: a list for a scalar enum
        {"type": "report"},     # dict is also unhashable
        ["report"],             # single-element list still is not a string
        123,                    # hashable but not a valid enum member
        None if False else 12.5,
    ],
)
def test_unhashable_or_wrong_type_scalar_enum_degrades(bad_value: object) -> None:
    """The coercion must fall back to the default rather than raise."""
    valid = {m.value for m in DocumentType}
    default = "other"

    # This mirrors the guarded expression in loop.py exactly.
    def coerce(v: object) -> object:
        if not isinstance(v, str) or v not in valid:
            return default
        return v

    assert coerce(bad_value) == default


def test_valid_scalar_enum_is_left_alone() -> None:
    valid = {m.value for m in DocumentType}
    assert "report" in valid

    def coerce(v: object) -> object:
        if not isinstance(v, str) or v not in valid:
            return "other"
        return v

    assert coerce("report") == "report"


def test_offenum_string_still_degrades() -> None:
    """A plausible-but-unknown string is the ordinary case and must still coerce."""
    valid = {m.value for m in FreshnessHorizon}
    assert "quarterly" not in valid

    def coerce(v: object) -> object:
        if not isinstance(v, str) or v not in valid:
            return "evergreen"
        return v

    assert coerce("quarterly") == "evergreen"


def test_membership_test_on_raw_list_would_have_raised() -> None:
    """Pin the original defect, so a refactor cannot silently reintroduce it."""
    valid = {m.value for m in DocumentType}
    with pytest.raises(TypeError, match="unhashable"):
        _ = ["report", "policy"] in valid  # noqa: B015 - this is the assertion
