"""Verify the Stage 2 audit fixes resolve to the intended targets."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.data.cleaning.stage2_map import _load_mapping, _remap

REPO_ROOT = Path(__file__).resolve().parents[1]
MAPPING_PATH = REPO_ROOT / "configs" / "data" / "label_mapping.yaml"


@pytest.fixture(scope="module")
def mapping() -> dict:
    return _load_mapping(MAPPING_PATH)


@pytest.mark.parametrize(
    "src_plant,src_disease,exp_plant,exp_disease",
    [
        # Class-level merges (duplicates)
        ("apple", "cedar_apple_rust", "apple", "rust"),
        ("corn", "common_rust", "corn", "rust"),
        ("corn", "leaf_blight", "corn", "northern_leaf_blight"),
        ("tomato", "bacterial_leaf_spot", "tomato", "bacterial_spot"),
        # Disease name standardizations (class-scoped renames)
        ("soybean", "frog_eye_leaf_spot", "soybean", "frogeye_leaf_spot"),
        ("soybean", "mosaic", "soybean", "mosaic_virus"),
        ("tomato", "spider_mites_two_spotted_spider_mite", "tomato", "two_spotted_spider_mites"),
        ("grape", "blight_isariopsis_leaf_spot", "grape", "isariopsis_leaf_spot"),
    ],
)
def test_stage2_audit_fixes(mapping, src_plant, src_disease, exp_plant, exp_disease):
    got_plant, got_disease = _remap(src_plant, src_disease, mapping)
    assert (got_plant, got_disease) == (exp_plant, exp_disease)


def test_merge_targets_are_not_themselves_remapped(mapping):
    """Once a class has been merged to its target, re-mapping should be a fixed point."""
    targets = [
        ("apple", "rust"),
        ("corn", "rust"),
        ("corn", "northern_leaf_blight"),
        ("tomato", "bacterial_spot"),
        ("soybean", "frogeye_leaf_spot"),
        ("soybean", "mosaic_virus"),
        ("tomato", "two_spotted_spider_mites"),
        ("grape", "isariopsis_leaf_spot"),
    ]
    for plant, disease in targets:
        assert _remap(plant, disease, mapping) == (plant, disease)
