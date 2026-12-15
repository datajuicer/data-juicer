import json

import pytest

from data_juicer import catalog
from data_juicer.config.config import build_base_parser


def test_all_recipe_fields_are_discoverable():
    cfg = catalog.global_config
    names = cfg.list()
    actions = {a.dest for a in build_base_parser()._actions}
    assert set(names) == actions - {"help", "print_config", "config", "auto"}
    assert len(names) == len(set(names))
    for group in cfg.groups():
        for key in cfg.list(group):
            field = cfg.describe(key)
            assert field["group"] == group
            json.dumps(field)
    json.dumps(catalog.overview())


@pytest.mark.parametrize("parent", ["dataset", "validators", "generated_dataset_config"])
def test_option_keys_round_trip(parent):
    cfg = catalog.global_config
    field = cfg.describe(parent)
    (key,) = field["option_keys"]
    detail = cfg.describe(key)
    assert detail["parent"] == parent
    assert sorted(detail["options"]) == field["options"]
    json.dumps(detail)


def test_registered_loading_combinations():
    detail = catalog.global_config.describe("dataset.configs[].type")
    hf = {row["executor"]: row for row in detail["options"]["remote"] if row["source"] == "huggingface"}
    assert hf["default"]["implemented"]
    assert "path" in hf["default"]["required_fields"]
    assert not hf["ray"]["implemented"]


def test_sections_choices_and_unknown_keys():
    cfg = catalog.global_config
    assert "checkpoint.strategy" in cfg.describe("checkpoint")["option_keys"]
    assert "manual" in cfg.describe("checkpoint.strategy")["options"]
    with pytest.raises(KeyError):
        cfg.describe("validators[].missing")
    cfg.describe("validators")["default"].append("invalid")
    assert cfg.describe("validators")["default"] == []


def test_operator_lookup():
    name = "text_length_filter"
    assert name in catalog.operators.list()
    assert name in catalog.operators.search("text length")
    detail = catalog.operators.describe(name)
    assert detail["parameters"]["min_len"]["default"] == 10
    assert "text_key" not in detail["parameters"]
    common = catalog.operators.common_parameters()
    assert common["text_key"]["default"] == "text"
    assert common["adaptive_batching"]["type"] == "bool"
    assert common["adaptive_batching"]["default"] is None
    assert all(field["description"] for field in common.values())
    expanded = catalog.operators.describe(name, include_common=True)["parameters"]
    assert expanded["text_key"] == common["text_key"]
    assert expanded["input_columns"] == common["input_columns"]
    assert catalog.operators.describe("general_fused_op")["parameters"]["batch_size"]["default"] == 1
    json.dumps(detail, allow_nan=False)


def test_filter_parameter_types_match_validation():
    from data_juicer import recipe

    name = "specified_numeric_field_filter"
    fields = catalog.operators.describe(name)["parameters"]
    for key in ("min_closed_interval", "max_closed_interval", "reversed_range"):
        assert fields[key]["type"] == "bool"
        result = recipe.validate({"process": [{name: {key: "false"}}]})
        assert result["status"] == "invalid"
        assert result["issues"][0]["path"] == f"process[0].{name}.{key}"


def test_registered_filter_shares_parameters_with_catalog_and_preflight(monkeypatch):
    from data_juicer import recipe
    from data_juicer.ops import load_ops
    from data_juicer.ops.base_op import OPERATORS, Filter

    monkeypatch.setattr(OPERATORS, "_modules", {})
    name = "example_rating_filter"
    assert name not in catalog.operators.search(op_type="filter")

    @OPERATORS.register_module(name)
    class RatingFilter(Filter):
        def __init__(self, cutoff: int = 7, **kwargs):
            super().__init__(**kwargs)
            self.cutoff = cutoff

        def process_single(self, sample):
            return self.get_keep_boolean(sample["rating"], min_val=self.cutoff)

    assert name in catalog.operators.search(op_type="filter")
    fields = catalog.operators.describe(name)["parameters"]
    assert fields["cutoff"]["type"] == "int"
    assert fields["cutoff"]["default"] == 7
    assert fields["min_closed_interval"]["type"] == "bool"
    assert fields["min_closed_interval"]["default"] is True
    assert recipe.validate({"process": [{name: {"cutoff": "seven"}}]})["status"] == "invalid"

    for params, keep in [({}, True), ({"min_closed_interval": False}, False)]:
        process = [{name: params}]
        assert recipe.validate({"process": process}) == {"status": "valid", "issues": []}
        (op,) = load_ops(process)
        assert op.process_single({"rating": 7}) is keep


def test_process_example_is_a_recipe_fragment():
    example = catalog.global_config.describe("process")["example"]
    parsed = build_base_parser().parse_object(example, defaults=False, env=False)
    assert parsed.process == [{"text_length_filter": {"min_len": 100}}]
    assert "min_len" in catalog.operators.describe("text_length_filter")["parameters"]


def test_option_registry_updates_are_visible(monkeypatch):
    from data_juicer.core.data.data_validator import DataValidatorRegistry

    class ExampleValidator:
        """Registered by an application."""

    monkeypatch.setattr(DataValidatorRegistry, "_validators", DataValidatorRegistry._validators.copy())
    DataValidatorRegistry.register("example")(ExampleValidator)
    field = catalog.global_config.describe("validators")
    assert "example" in field["options"]
    assert catalog.global_config.describe(field["option_keys"][0])["options"]["example"] == ExampleValidator.__doc__


def test_new_option_source_is_discovered_from_parser(monkeypatch):
    parser = build_base_parser()
    group = next(group for group in parser._action_groups if group.title == "input")
    action = group.add_argument("--example_reader", type=dict)
    action.option_source = (".format", lambda: {"example": "Example format"})
    cfg = catalog.global_config
    with monkeypatch.context() as patch:
        patch.setattr("data_juicer.config.config.build_base_parser", lambda: parser)
        cfg._groups.cache_clear()
        try:
            detail = cfg.describe("example_reader")
            assert detail["option_keys"] == ["example_reader.format"]
            assert detail["options"] == ["example"]
            assert cfg.describe("example_reader.format")["options"] == {"example": "Example format"}
        finally:
            cfg._groups.cache_clear()


def test_catalog_search_modes():
    ops = catalog.operators
    assert ops.search("text length", op_type="filter", top_k=1) == ["text_length_filter"]
    assert ops.search("^text_length_filter$", mode="regex", fields=["name"]) == ["text_length_filter"]
    assert "text_length_filter" in ops.search(op_type="filter", tags=["text", "cpu"])
    assert "text_length_filter" not in ops.search(op_type="mapper")


def test_exact_operator_detail_uses_only_the_named_record(monkeypatch):
    from data_juicer.tools.op_search import OPRecord, OPSearcher

    name = "text_length_filter"
    indexed = OPSearcher([name], include_paths=False).all_ops[name]
    expected = indexed.describe()
    constructed = []
    original = OPRecord.__init__

    def track(self, name, *args, **kwargs):
        constructed.append(name)
        original(self, name, *args, **kwargs)

    monkeypatch.setattr(OPRecord, "__init__", track)
    detail = catalog.operators.describe(name)
    assert constructed == [name]
    assert detail == expected
    assert detail["type"] == "filter"
    assert "text" in detail["tags"]
    assert detail["signature"] == str(indexed.sig)
    assert catalog.operators.describe(name, include_common=True) == indexed.describe(include_common=True)
