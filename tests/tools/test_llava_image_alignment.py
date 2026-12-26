import json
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
        dj_to_llava,
    )
    from tools.fmt_conversion.multimodal.source_format_to_data_juicer_format import (
        llava_to_dj,
    )

    return llava_to_dj.main, dj_to_llava.main


@pytest.mark.parametrize(
    "second_question, broadcast, expected_counts",
    [
        ("Which wheel?", False, [1, 0, 0]),
        ("Which wheel?\n<image>", False, [1, 1, 0]),
        ("Which wheel?\n<image>", True, [1, 1, 1]),
        ("Which wheel?", True, [1, 1, 1]),
    ],
)
def test_multi_turn_image_references(tmp_path, converters, second_question, broadcast, expected_counts):
    to_dj, to_llava = converters
    source = tmp_path / "input.json"
    intermediate = tmp_path / "dj.jsonl"
    restored = tmp_path / "output.json"
    sample = {
        "id": "bike",
        "image": "photos/bike.jpg",
        "conversations": [
            {"from": "human", "value": "<image>\nWhat is this?"},
            {"from": "gpt", "value": "A bike with a flat tire."},
            {"from": "human", "value": second_question},
            {"from": "gpt", "value": "The front one."},
            {"from": "human", "value": "What color is it?"},
            {"from": "gpt", "value": "Red."},
        ],
    }
    source.write_text(json.dumps([sample]))
    to_dj(str(source), str(intermediate), split_chunk=True, image_broadcast=broadcast, image_broadcast_pos="follow")
    row = json.loads(intermediate.read_text())
    chunks = row["text"].split(SpecialTokens.eoc)
    assert chunks.pop() == ""
    assert [chunk.count("<image>") for chunk in chunks] == expected_counts
    assert row["images"] == [sample["image"]] * sum(expected_counts)

    to_llava(str(intermediate), str(restored), keep_only_first_image=False)
    if broadcast:
        if second_question == "Which wheel?":
            sample["conversations"][2]["value"] = "<image>\nWhich wheel?"
        sample["conversations"][4]["value"] = "<image>\nWhat color is it?"
    assert json.loads(restored.read_text()) == [sample]


@pytest.mark.parametrize("image, rounds", [("", 1), ("bridge.jpg", 1), ("bridge.jpg", 2)])
def test_caption_image_alignment(tmp_path, converters, image, rounds):
    to_dj, _ = converters
    source = tmp_path / "input.json"
    target = tmp_path / "dj.jsonl"
    turns = [
        {"from": "human", "value": "<pic>\nDescribe it." if image else "Describe it."},
        {"from": "gpt", "value": "A bridge."},
        {"from": "human", "value": "In more detail?"},
        {"from": "gpt", "value": "A wooden bridge."},
    ]
    sample = {"id": "bridge", "conversations": turns[: 2 * rounds]}
    if image:
        sample["image"] = image
    source.write_text(json.dumps([sample]))
    to_dj(str(source), str(target), split_chunk=True, image_special_token="<pic>", only_keep_caption=True)
    row = json.loads(target.read_text())
    assert row["images"] == ([image] * rounds if image else [])
    expected = ["<pic>\nA bridge.", "<pic>\nA wooden bridge."] if image else ["A bridge."]
    assert row["text"] == "\n".join(f"{caption} {SpecialTokens.eoc}" for caption in expected[:rounds])
