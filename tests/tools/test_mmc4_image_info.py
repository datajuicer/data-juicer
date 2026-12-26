import json
import os
import sys
from importlib.util import find_spec
from types import ModuleType

import pytest

from data_juicer.utils.mm_utils import SpecialTokens


@pytest.fixture
def converters(monkeypatch):
    if find_spec("fire") is None:  # Only needed by the CLI entry points.
        monkeypatch.setitem(sys.modules, "fire", ModuleType("fire"))
    from tools.fmt_conversion.multimodal.data_juicer_format_to_target_format import (
        dj_to_mmc4,
    )
    from tools.fmt_conversion.multimodal.source_format_to_data_juicer_format import (
        mmc4_to_dj,
    )

    return mmc4_to_dj.main, dj_to_mmc4.main


@pytest.mark.parametrize("position", ["before", "after"])
def test_round_trip_without_original_metadata(tmp_path, converters, position):
    to_dj, to_mmc4 = converters
    source = tmp_path / "source.jsonl"
    intermediate = tmp_path / "dj.jsonl"
    target = tmp_path / "result.jsonl"
    sample = {
        "text_list": ["Two maps.", "An introduction.", "The route."],
        "image_info": [
            {"image_name": "route.jpg", "matched_text_index": 2},
            {"image_name": "north.jpg", "matched_text_index": 0},
            {"image_name": "south.jpg", "matched_text_index": 0},
        ],
    }
    source.write_text(json.dumps(sample) + "\n")
    to_dj(str(source), str(intermediate), keep_other_fields=False, image_special_token_insert_pos=position)
    row = json.loads(intermediate.read_text())
    assert "image_info" not in row
    assert row["images"] == ["north.jpg", "south.jpg", "route.jpg"]
    to_mmc4(str(intermediate), str(target))
    result = json.loads(target.read_text())
    assert result["text_list"] == sample["text_list"]
    assert result["image_info"] == [sample["image_info"][i] for i in (1, 2, 0)]


@pytest.mark.parametrize(
    "directory, later, earlier",
    [
        ("photos", "bridge.jpg", "boat.jpg"),
        ("photos", "1.jpg", "11.jpg"),
        ("photos", "boat.jpg", os.path.join("bay", "boat.jpg")),
        ("photos", "boat.jpg", "boat.jpg"),
        ("images", os.path.join("images", "a.jpg"), "a.jpg"),
        pytest.param(os.path.abspath("images"), os.path.join("images", "a.jpg"), "a.jpg", id="absolute-prefix"),
    ],
)
def test_restore_original_order_and_metadata_per_occurrence(tmp_path, converters, directory, later, earlier):
    to_dj, to_mmc4 = converters
    source = tmp_path / "source.jsonl"
    intermediate = tmp_path / "dj.jsonl"
    target = tmp_path / "result.jsonl"
    sample = {
        "text_list": ["A boat.", "Across the bay."],
        "image_info": [
            {"image_name": later, "matched_text_index": 1, "matched_sim": 0.4, "raw_url": "source-1"},
            {"image_name": earlier, "matched_text_index": 0, "matched_sim": 0.8, "raw_url": "source-0"},
        ],
        "similarity_matrix": [[0.1, 0.4], [0.8, 0.2]],
    }
    source.write_text(json.dumps(sample) + "\n")
    to_dj(str(source), str(intermediate), image_dir=directory)
    to_mmc4(str(intermediate), str(target))
    for entry in sample["image_info"]:
        entry["image_name"] = os.path.join(directory, entry["image_name"])
    assert json.loads(target.read_text()) == sample


@pytest.mark.parametrize("first_image", ["new.png", "reordered.png", "unremoved.png"])
def test_keep_current_image_order_within_a_sentence(tmp_path, converters, first_image):
    to_dj, to_mmc4 = converters
    source = tmp_path / "dj.jsonl"
    target = tmp_path / "result.jsonl"
    token = SpecialTokens.image
    row = {
        "images": [first_image, "kept.png"],
        "text": f"{token} {token} A pair. {SpecialTokens.eoc}",
        "image_info": [
            {"image_name": "removed.png", "matched_text_index": 0, "matched_sim": 0.8},
            {"image_name": "kept.png", "matched_text_index": 2, "matched_sim": 0.7},
            {"image_name": "reordered.png", "matched_text_index": 2},
        ],
    }
    source.write_text(json.dumps(row) + "\n")
    to_mmc4(str(source), str(target), keep_dj_fields=True)
    result = json.loads(target.read_text())
    assert result["text_list"] == ["A pair."]
    assert result["image_info"] == [
        {"image_name": first_image, "matched_text_index": 0},
        {"image_name": "kept.png", "matched_text_index": 0, "matched_sim": 0.7},
    ]
    assert result["images"] == row["images"]
    assert result["text"] == row["text"]
    reimported = tmp_path / "reimported.jsonl"
    to_dj(str(target), str(reimported), keep_other_fields=False)
    assert json.loads(reimported.read_text())["images"] == row["images"]


@pytest.mark.parametrize(
    "names, kept, expected",
    [
        pytest.param(["a.jpg", "images/a.jpg"], [0, 1], [0, 1], id="nested"),
        pytest.param(["images/a.jpg", "a.jpg"], [1, 0], [1, 0], id="nested-reordered"),
        pytest.param(["a.jpg", "images/a.jpg", "b.jpg"], [0, 2], [0, 2], id="shared-prefix"),
        pytest.param([os.path.abspath("a.jpg"), "a.jpg", "b.jpg"], [1, 0, 2], [1, 0, 2], id="absolute-name"),
        pytest.param(["a.jpg", "images/a.jpg"], [0], [None], id="ambiguous-short"),
        pytest.param(["a.jpg", "images/a.jpg"], [1], [None], id="ambiguous-nested"),
        pytest.param(["a.jpg", "a.jpg"], [0, 1], [0, 1], id="both-occurrences"),
        pytest.param(["a.jpg", "a.jpg", "b.jpg"], [1, 2], [None, 2], id="removed-duplicate"),
        pytest.param(["a.jpg"], [0, 0], [None, None], id="added-duplicate"),
    ],
)
def test_align_image_metadata_after_edits(tmp_path, converters, names, kept, expected):
    to_dj, to_mmc4 = converters
    source = tmp_path / "source.jsonl"
    intermediate = tmp_path / "dj.jsonl"
    target = tmp_path / "result.jsonl"
    original = [
        {
            "image_name": os.path.normpath(name),
            "matched_text_index": 0,
            "matched_sim": (0.8, 0.4, 0.3)[i],
            "raw_url": f"source-{i}",
        }
        for i, name in enumerate(names)
    ]
    source.write_text(json.dumps({"image_info": original, "text_list": ["A map."]}) + "\n")
    to_dj(str(source), str(intermediate), image_dir="images")
    row = json.loads(intermediate.read_text())
    row["images"] = [row["images"][i] for i in kept]
    row["text"] = f"{SpecialTokens.image} " * len(kept) + "A map."
    intermediate.write_text(json.dumps(row) + "\n")
    to_mmc4(str(intermediate), str(target))
    assert json.loads(target.read_text())["image_info"] == [
        {**(original[i] if i is not None else {}), "image_name": image, "matched_text_index": 0}
        for image, i in zip(row["images"], expected)
    ]
    to_dj(str(target), str(intermediate))
    assert json.loads(intermediate.read_text())["images"] == row["images"]
