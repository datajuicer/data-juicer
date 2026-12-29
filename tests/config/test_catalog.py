import json
from pathlib import Path

import pytest

import data_juicer as dj
from data_juicer.config.config import build_base_parser


def test_all_recipe_fields_are_discoverable():
    cfg = dj.config
    names = cfg.list()
    actions = {a.dest for a in build_base_parser()._actions}
    assert set(names) == actions - {"help", "print_config", "config", "auto"}
    assert len(names) == len(set(names))
    for group in dj.overview("config")["groups"]:
        for key in cfg.list(group):
            field = cfg.describe(key)
            assert field["group"] == group
            json.dumps(field)
    overview = dj.overview()
    assert {"dj-mcp", "dj-install", "dj-process", "dj-analyze"} <= overview["commands"].keys()
    assert "dj-observe" not in overview["commands"]
    root = Path(dj.__file__).resolve().parents[1]
    if (root / "hatch_build.py").is_file():
        tools = overview["source_tools"]
        assert {"tools/distributed_deduplication", "tools/mm_eval/vbench_metrics"} <= set(tools)
        assert all((root / path).exists() for path in tools)
    else:
        assert "source_tools" not in overview
    assert set(overview["modules"]) == {"ops", "recipe", "config", "job"}
    for module in overview["modules"]:
        detail = dj.overview(module)
        json.dumps(detail, allow_nan=False)
        for name in detail["functions"]:
            assert callable(getattr(getattr(dj, module), name))
    assert "validate" in dj.overview("recipe")["functions"]
    jobs = dj.overview("job")["functions"]
    assert {"list_running_jobs", "create_snapshot", "stop_job", "events", "status"} <= jobs.keys()
    assert jobs["events"]["parameters"]["after"]["default"] is None
    assert "mode" in dj.overview("ops")["functions"]["search"]["parameters"]
    assert dj.ops.describe("llm_task_relevance_filter")["capabilities"]["attribution_filter"]
    json.dumps(overview, allow_nan=False)
    with pytest.raises(ValueError, match="Unknown module"):
        dj.overview("__dict__")


def test_overview_does_not_initialize_operators():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import data_juicer as dj
assert 'ops' in dir(dj)
assert 'ops' in dj.overview()['modules']
assert 'data_juicer.ops' not in sys.modules
assert 'data_juicer.recipe' not in sys.modules
assert 'mcp' not in sys.modules
assert dj.job is __import__('data_juicer.utils.job', fromlist=['job'])
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("parent", ["dataset", "validators", "generated_dataset_config"])
def test_option_keys_round_trip(parent):
    cfg = dj.config
    field = cfg.describe(parent)
    (key,) = field["option_keys"]
    detail = cfg.describe(key)
    assert detail["parent"] == parent
    assert sorted(detail["options"]) == field["options"]
    json.dumps(detail)


def test_registered_loading_combinations():
    detail = dj.config.describe("dataset.configs[].type")
    hf = {row["executor"]: row for row in detail["options"]["remote"] if row["source"] == "huggingface"}
    assert hf["default"]["implemented"]
    assert "path" in hf["default"]["required_fields"]
    assert not hf["ray"]["implemented"]
    assert hf["default"]["parameters"]["path"] == {"required": True, "type": "str"}
    assert "constraint" in hf["default"]["parameters"]["limit"]
    assert hf["default"]["parameters"]["weight"]["default"] == 1.0


def test_sections_choices_and_unknown_keys():
    cfg = dj.config
    assert "checkpoint.strategy" in cfg.describe("checkpoint")["option_keys"]
    assert "manual" in cfg.describe("checkpoint.strategy")["options"]
    with pytest.raises(KeyError):
        cfg.describe("validators[].missing")
    cfg.describe("validators")["default"].append("invalid")
    assert cfg.describe("validators")["default"] == []


def test_operator_lookup():
    name = "text_length_filter"
    from data_juicer.ops import OPERATORS

    assert dj.ops.search() == sorted(OPERATORS.modules)
    assert dj.ops.search(top_k=3) == dj.ops.search()[:3]
    assert dj.ops.search(top_k=0) == []
    with pytest.raises(ValueError, match="nonnegative"):
        dj.ops.search(top_k=-1)
    assert name in dj.ops.search("text length")
    detail = dj.ops.describe(name)
    assert detail["parameters"]["min_len"]["default"] == 10
    assert detail["capabilities"]["produces_stats"]
    assert "ray" in detail["capabilities"]["executors"]
    assert not dj.ops.describe("suffix_filter")["capabilities"]["produces_stats"]
    assert dj.ops.describe("agent_dialog_normalize_mapper")["capabilities"]["produces_meta"]
    assert "text_key" not in detail["parameters"]
    common = dj.ops.describe(name, include_common=True)["parameters"]
    assert common["text_key"]["default"] == "text"
    assert common["adaptive_batching"]["type"] == "bool"
    assert common["adaptive_batching"]["default"] is None
    assert all(field["description"] for key, field in common.items() if key not in detail["parameters"])
    assert "input_columns" in common
    assert dj.ops.describe("general_fused_op")["parameters"]["batch_size"]["default"] == 1
    json.dumps(detail, allow_nan=False)


def test_filter_parameter_types_match_validation():
    from data_juicer import recipe

    name = "specified_numeric_field_filter"
    fields = dj.ops.describe(name)["parameters"]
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
    assert name not in dj.ops.search(op_type="filter")

    @OPERATORS.register_module(name)
    class RatingFilter(Filter):
        def __init__(self, cutoff: int = 7, **kwargs):
            super().__init__(**kwargs)
            self.cutoff = cutoff

        def process_single(self, sample):
            return self.get_keep_boolean(sample["rating"], min_val=self.cutoff)

    assert name in dj.ops.search(op_type="filter")
    fields = dj.ops.describe(name)["parameters"]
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
    example = dj.config.describe("process")["example"]
    parsed = build_base_parser().parse_object(example, defaults=False, env=False)
    assert parsed.process == [{"text_length_filter": {"min_len": 100}}]
    assert "min_len" in dj.ops.describe("text_length_filter")["parameters"]


def test_option_registry_updates_are_visible(monkeypatch):
    from data_juicer.core.data.data_validator import DataValidatorRegistry

    class ExampleValidator:
        """Registered by an application."""

    monkeypatch.setattr(DataValidatorRegistry, "_validators", DataValidatorRegistry._validators.copy())
    DataValidatorRegistry.register("example")(ExampleValidator)
    field = dj.config.describe("validators")
    assert "example" in field["options"]
    assert dj.config.describe(field["option_keys"][0])["options"]["example"]["description"] == ExampleValidator.__doc__


def test_new_option_source_is_discovered_from_parser(monkeypatch):
    parser = build_base_parser()
    group = next(group for group in parser._action_groups if group.title == "input")
    action = group.add_argument("--example_reader", type=dict)
    action.option_source = (".format", lambda: {"example": "Example format"})
    cfg = dj.config
    with monkeypatch.context() as patch:
        patch.setattr("data_juicer.config.config.build_base_parser", lambda: parser)
        cfg._discovery._groups.cache_clear()
        try:
            detail = cfg.describe("example_reader")
            assert detail["option_keys"] == ["example_reader.format"]
            assert detail["options"] == ["example"]
            assert cfg.describe("example_reader.format")["options"] == {"example": "Example format"}
        finally:
            cfg._discovery._groups.cache_clear()


def test_catalog_search_modes():
    ops = dj.ops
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
    detail = dj.ops.describe(name)
    assert constructed == [name]
    assert detail == expected
    assert detail["type"] == "filter"
    assert "text" in detail["tags"]
    assert detail["signature"] == str(indexed.sig)
    assert dj.ops.describe(name, include_common=True) == indexed.describe(include_common=True)


def test_executor_options_come_from_runtime_implementations():
    from data_juicer.core import Exporter, RayExporter

    field = dj.config.describe("executor_type")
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

    describe = dj.config.describe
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
    detail = dj.ops.describe(name)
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


def test_analysis_coverage_and_fusion_use_runtime_declarations():
    source = {"process": [{"text_length_filter": {}}, {"whitespace_normalization_mapper": {}}]}
    assert dj.recipe.validate(source)["issues"] == []
    report = dj.recipe.validate(source, operation="analysis")
    assert report["status"] == "valid"
    (issue,) = report["issues"]
    assert issue["code"] == "analysis_operator_skipped"
    assert issue["severity"] == "warning"
    assert issue["path"] == "process[1].whitespace_normalization_mapper"
    assert dj.ops.describe("maximum_line_length_filter")["capabilities"]["filter_fusion_key"]
    assert dj.ops.describe("whitespace_normalization_mapper")["capabilities"]["filter_fusion_key"] is None
    assert dj.ops.describe("image_deduplicator")["capabilities"]["filter_fusion_key"] is None


def test_legacy_http_job_routes_are_unchanged():
    pytest.importorskip("fastapi")
    import service

    prefix = "/data_juicer/utils/job/"
    paths = {route.path[len(prefix) :] for route in service.app.routes if route.path.startswith(prefix)}
    assert paths == {"list_running_jobs", "create_snapshot"}


def test_multiword_name_match_before_search_limit():
    assert dj.ops.search("image size filter", top_k=1) == ["image_size_filter"]
