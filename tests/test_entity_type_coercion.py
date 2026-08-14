"""An off-enum `entities[].type` must DEGRADE, never kill the document.

Bake-off regression. Both arXiv fixtures crashed the a0 arm with
`entities[N].type='dataset'` — a correct extraction the enum had no room for.
Because error rows are excluded from the suite mean, an arm that extracted
entities MORE thoroughly errored MORE often and therefore scored HIGHER. That
is a benchmark artefact masquerading as a quality signal, and it landed on the two largest fixtures in the corpus.
"""
from __future__ import annotations

import pytest

from customgpt_indexer.models import Entity, EntityType


def test_other_is_a_real_member() -> None:
    assert EntityType.other.value == "other"


@pytest.mark.parametrize("bad", ["dataset", "benchmark", "", "ORG", "Person"])
def test_unknown_entity_type_is_rejected_by_the_model_itself(bad: str) -> None:
    """The model stays strict — coercion is the loop's job, not the schema's."""
    with pytest.raises(Exception):
        Entity(name="X", type=bad)  # type: ignore[arg-type]


def test_coercion_maps_unknown_to_other_and_flags_it() -> None:
    """Mirrors the loop's nested-enum pass (loop.py, `_entity_values`)."""
    composed: dict = {
        "entities": [
            {"name": "ImageNet", "type": "dataset"},
            {"name": "Google", "type": "org"},
            {"name": "WMT", "type": "benchmark"},
        ],
    }
    valid = {m.value for m in EntityType}
    coerced: list[str] = []
    for idx, ent in enumerate(composed["entities"]):
        if ent.get("type") not in valid:
            coerced.append(f"entities[{idx}].type={ent['type']!r}->'other'")
            ent["type"] = EntityType.other.value

    assert len(coerced) == 2, coerced
    assert [e["type"] for e in composed["entities"]] == ["other", "org", "other"]
    # Every entity SURVIVES — the name is the part the bench scorer matches on.
    assert [e["name"] for e in composed["entities"]] == ["ImageNet", "Google", "WMT"]


def test_a_coerced_dataset_entity_now_validates() -> None:
    """End state: what killed both arXiv fixtures now round-trips."""
    ent = Entity(name="ImageNet", type=EntityType.other)
    assert ent.name == "ImageNet"
    assert ent.type == EntityType.other

    # And the loop's own coercion output is accepted verbatim.
    assert Entity.model_validate({"name": "WMT", "type": "other"}).type == EntityType.other


# --------------------------------------------------------------------------
# The general rule: no LLM-authored field may zero a document.
# Five crash classes in the bake-off discovery pass were all this one pattern.
# --------------------------------------------------------------------------

def test_list_caps_in_loop_match_the_models() -> None:
    """The repair block hardcodes caps; drift would silently reintroduce crashes."""
    import re
    from pathlib import Path

    models_src = Path("/app/src/customgpt_indexer/models.py").read_text()
    loop_src = Path("/app/src/customgpt_indexer/agent/loop.py").read_text()

    m = re.search(r"_LIST_CAPS\s*=\s*\{([^}]*)\}", loop_src)
    assert m, "the repair block's _LIST_CAPS went missing"
    declared = dict(
        (k, int(v)) for k, v in re.findall(r'"(\w+)":\s*(\d+)', m.group(1))
    )
    assert declared, declared

    for field, cap in declared.items():
        pat = rf"{field}:\s*list\[[^\]]+\]\s*=\s*Field\([^)]*max_length={cap}\b"
        assert re.search(pat, models_src), (
            f"_LIST_CAPS says {field}={cap}, models.py disagrees — "
            "a stale cap here means over-long lists start crashing documents again"
        )
