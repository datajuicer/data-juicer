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
    for group in catalog.overview()["groups"]:
        for key in cfg.list(group):
            field = cfg.describe(key)
            assert field["group"] == group
            json.dumps(field)
    overview = catalog.overview()
    assert {"dj-mcp", "dj-install", "dj-observe", "dj-process", "dj-analyze"} <= overview["commands"].keys()
    assert {"list_running_jobs", "create_snapshot", "stop_job"} <= overview["jobs"].keys()
    assert "validate" in overview["tasks"]
    assert overview["observation"]["events"]["parameters"]["after"]["default"] is None
    json.dumps(overview, allow_nan=False)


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
    assert hf["default"]["parameters"]["path"] == {"required": True, "type": "str"}
    assert "constraint" in hf["default"]["parameters"]["limit"]
    assert hf["default"]["parameters"]["weight"]["default"] == 1.0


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
    from data_juicer.ops import OPERATORS

    assert catalog.operators.search() == sorted(OPERATORS.modules)
    assert catalog.operators.search(top_k=3) == catalog.operators.search()[:3]
    assert catalog.operators.search(top_k=0) == []
    with pytest.raises(ValueError, match="nonnegative"):
        catalog.operators.search(top_k=-1)
    assert name in catalog.operators.search("text length")
    detail = catalog.operators.describe(name)
    assert detail["parameters"]["min_len"]["default"] == 10
    assert detail["capabilities"]["produces_stats"]
    assert "ray" in detail["capabilities"]["executors"]
    assert not catalog.operators.describe("suffix_filter")["capabilities"]["produces_stats"]
    assert catalog.operators.describe("agent_dialog_normalize_mapper")["capabilities"]["produces_meta"]
    assert "text_key" not in detail["parameters"]
    common = catalog.operators.describe(name, include_common=True)["parameters"]
    assert common["text_key"]["default"] == "text"
    assert common["adaptive_batching"]["type"] == "bool"
    assert common["adaptive_batching"]["default"] is None
    assert all(field["description"] for key, field in common.items() if key not in detail["parameters"])
    assert "input_columns" in common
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
    assert (
        catalog.global_config.describe(field["option_keys"][0])["options"]["example"]["description"]
        == ExampleValidator.__doc__
    )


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


def test_executor_options_come_from_runtime_implementations():
    from data_juicer.core import Exporter, RayExporter

    field = catalog.global_config.describe("executor_type")
    backends = field["details"]
    assert sorted(backends) == sorted(field["options"])
    assert backends["default"]["export_types"] == sorted(Exporter._router())
    assert backends["ray_partitioned"]["export_types"] == sorted(RayExporter._SUPPORTED_FORMATS)
    assert backends["ray_partitioned"]["data_backend"] == "ray"
    assert backends["ray_partitioned"]["analyze"]["class_name"] == "RayAnalyzer"
    assert "skip_export" in backends["ray"]["process"]["run_options"]
    assert "skip_export" not in backends["ray_partitioned"]["process"]["run_options"]


def test_registered_input_parameter_descriptions_match_validation():
    from data_juicer import recipe

    describe = catalog.global_config.describe
    formatter = describe("generated_dataset_config.type")["options"]["EmptyFormatter"]["parameters"]
    assert formatter["length"]["required"]
    assert formatter["length"]["type"] == "int"
    assert formatter["feature_keys"]["default"] == []
    assert recipe.validate({"generated_dataset_config": {"type": "EmptyFormatter"}})["status"] == "invalid"
    validator = describe("validators[].type")["options"]["required_fields"]["parameters"]
    assert validator["required_fields"]["required"]
    assert validator["sample_size"]["default"] == 100
    assert "float" in validator["field_types"]["value_options"]
    validator["field_types"]["default"]["score"] = "float"
    assert describe("validators[].type")["options"]["required_fields"]["parameters"]["field_types"]["default"] == {}
    assert (
        recipe.validate({"validators": [{"type": "required_fields", "required_fields": "text"}]})["status"] == "invalid"
    )


def test_conditional_parameters_are_discoverable_without_instantiating_detector():
    from data_juicer import recipe

    name = "video_split_by_scene_mapper"
    detail = catalog.operators.describe(name)
    assert detail["accepts_kwargs"]
    detector = detail["parameters"]["detector"]
    variants = detector["extra_params_by_value"]
    assert set(detector["options"]) == set(variants)
    assert "luma_only" in variants[detector["default"]]
    assert "luma_only" not in variants["ThresholdDetector"]
    for choice, keys in variants.items():
        params = {"detector": choice, **dict.fromkeys(keys)}
        assert recipe.validate({"process": [{name: params}]})["issues"] == []
    report = recipe.validate({"process": [{name: {"detector": "missing"}}]})
    assert report["status"] == "invalid"
    assert report["issues"][0]["path"] == f"process[0].{name}.detector"
