from argparse import ArgumentError
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml

from data_juicer import recipe
from data_juicer.config.config import build_base_parser
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


@pytest.mark.parametrize("example", ["process_simple/process.yaml", "analyze_simple/analyzer.yaml"])
def test_repository_recipe(example):
    path = Path(__file__).resolve().parents[2] / "demos" / example
    result = recipe.validate(path)
    assert result == recipe.validate(str(path)) == recipe.validate(yaml.safe_load(path.read_text()))
    assert result == {"status": "valid", "issues": []}


@pytest.mark.parametrize("strategy", ["manual", "sometimes"])
def test_choice_agrees_with_runtime_parser(strategy):
    data = {"checkpoint": {"strategy": strategy}}
    parser = build_base_parser()
    parser.exit_on_error = False
    try:
        parser.parse_object(data, env=False)
        expected = "valid"
    except ArgumentError:
        expected = "invalid"
    assert recipe.validate(data)["status"] == expected


def test_independent_errors_and_shorthand():
    result = recipe.validate(
        {
            "process": [{"text_length_filter": None}, {"text_length_filter": {"min_lne": 3}}],
            "dataset": {"configs": [{"type": "local"}]},
            "np": 0,
        }
    )
    assert result["status"] == "invalid"
    assert {x["path"] for x in result["issues"]} == {
        "np",
        "process[1].text_length_filter.min_lne",
        "dataset.configs[0].path",
    }


def test_unresolved_operator_and_invalid_precedence(tmp_path):
    plugin = tmp_path / "plugin.py"
    plugin.write_text("raise AssertionError('plugin executed')")
    data = {
        "custom_operator_paths": [str(plugin)],
        "process": [{"custom_filter": None}, {"text_length_filter": {"min_lne": 3}}],
    }
    assert recipe.validate(data)["status"] == "incomplete"
    assert recipe.validate({**data, "np": 0})["status"] == "invalid"


def test_static_validation_has_no_job_side_effects(tmp_path):
    result = recipe.validate(
        {
            "work_dir": str(tmp_path / "job"),
            "dataset_path": str(tmp_path / "missing.jsonl"),
            "process": [{"text_length_filter": None}],
        }
    )
    assert result == {"status": "valid", "issues": []}
    assert not list(tmp_path.iterdir())


def test_yaml_error_location(tmp_path):
    path = tmp_path / "recipe.yaml"
    path.write_text("process: ]")
    (issue,) = recipe.validate(path)["issues"]
    assert (issue["code"], issue["line"], issue["column"]) == ("invalid_yaml", 1, 10)


def test_reports_each_invalid_operator_parameter():
    result = recipe.validate({"process": [{"text_length_filter": {"min_len": "oops", "max_len": "oops"}}]})
    assert result["status"] == "invalid"
    assert {issue["path"] for issue in result["issues"]} == {
        "process[0].text_length_filter.min_len",
        "process[0].text_length_filter.max_len",
    }


@pytest.mark.parametrize(
    "name, params, expected",
    [
        ("text_length_filter", {"min_len": 3.0}, "valid"),
        ("text_length_filter", {"min_len": "100"}, "invalid"),
        ("text_length_filter", {"text_key": 123}, "invalid"),
        ("image_deduplicator", {"consider_text": True, "lowercase": True}, "valid"),
        ("video_deduplicator", {"consider_text": True, "ignore_non_character": True}, "valid"),
        ("llm_task_relevance_filter", {"max_score": 0.8}, "valid"),
    ],
)
def test_recipe_and_execution_share_operator_contract(name, params, expected):
    from data_juicer.core.preflight import PipelineConfigError, pre_instantiation_check

    process = [{name: params}]
    result = recipe.validate({"process": process})
    assert result["status"] == expected
    if expected == "valid":
        pre_instantiation_check(process)
    else:
        with pytest.raises(PipelineConfigError) as exc:
            pre_instantiation_check(process)
        assert [issue.as_issue() for issue in exc.value.errors] == result["issues"]


def test_yaml_warning_preserves_operator_arguments(tmp_path, monkeypatch):
    from data_juicer.config.config import init_configs
    from data_juicer.core.preflight import pre_instantiation_check
    from data_juicer.ops import load_ops

    monkeypatch.chdir(tmp_path)
    extra = {"mode": "custom", "levels": [1, 2]}
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump({"process": [{"text_length_filter": {"min_lne": extra}}]}))

    report = recipe.validate(path)
    assert report["status"] == "valid"
    (issue,) = report["issues"]
    assert (issue["severity"], issue["code"], issue["path"]) == (
        "warning",
        "unrecognized_parameter",
        "process[0].text_length_filter.min_lne",
    )
    assert "min_len" in issue["suggestions"]
    cfg = init_configs(["--config", str(path)], load_configs_only=True)
    pre_instantiation_check(cfg.process)
    (op,) = load_ops(cfg.process)
    assert op._init_kwargs["min_lne"] == extra


def test_scene_detector_owns_its_conditional_parameters():
    name = "video_split_by_scene_mapper"
    params = {"luma_only": True, "kernel_size": 5}
    assert recipe.validate({"process": [{name: params}]}) == {"status": "valid", "issues": []}
    report = recipe.validate({"process": [{name: {**params, "detector": "ThresholdDetector"}}]})
    assert report["status"] == "valid"
    assert {(issue["severity"], issue["path"]) for issue in report["issues"]} == {
        ("warning", f"process[0].{name}.{key}") for key in params
    }


def test_run_checks_process_once_and_inherits_repeated_step_parameters(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from data_juicer.core import preflight
    from data_juicer.core.data import NestedDataset

    monkeypatch.chdir(tmp_path)
    check = Mock(wraps=preflight.process_issues)
    monkeypatch.setattr(preflight, "process_issues", check)
    result = recipe.run(
        {
            "work_dir": str(tmp_path),
            "np": 1,
            "process": [{"text_length_filter": {"min_len": 3}}, {"text_length_filter": {"max_len": 8}}],
        },
        dataset=NestedDataset.from_dict({"text": ["short", "this is long enough"]}),
        skip_export=True,
    )
    check.assert_called_once()
    steps = check.call_args.args[0]
    assert steps[1]["text_length_filter"]["min_len"] == 3
    assert list(result["text"]) == ["short"]


def test_repeated_steps_inherit_across_other_ops_and_respect_cli(tmp_path):
    from data_juicer.config.config import init_configs

    path = tmp_path / "recipe.yaml"
    path.write_text(
        "text_keys: body\n"
        "text_length_filter: {min_len: 20}\n"
        "process:\n"
        "  - text_length_filter: {min_len: 3, text_key: title}\n"
        "  - whitespace_normalization_mapper:\n"
        "  - text_length_filter: {max_len: 8}\n"
        "  - text_length_filter: {min_len: 5}\n"
        "  - text_length_filter:\n"
    )

    def steps(*args):
        cfg = init_configs(["--config", str(path), *args], load_configs_only=True)
        return [s["text_length_filter"] for s in cfg.process if "text_length_filter" in s]

    filters = steps()
    assert [f["min_len"] for f in filters] == [3, 3, 5, 5]
    assert [f["text_key"] for f in filters] == ["title", "body", "body", "body"]
    assert filters[0]["max_len"] > 8
    assert all(f["max_len"] == 8 for f in filters[1:])
    assert [f["min_len"] for f in steps("--text_length_filter.min_len=6")] == [6] * 4


def test_validation_and_runtime_inherit_required_and_nested_parameters():
    from data_juicer.config.config import init_recipe_mapping

    name = "llm_extract_mapper"
    data = {
        "process": [
            {name: {"input_keys": ["text"], "output_schema": {"label": "topic"}}},
            {name: {"output_schema": {"score": "confidence"}}},
        ]
    }
    assert recipe.validate(data) == {"status": "valid", "issues": []}
    first, second = init_recipe_mapping(data, load_configs_only=True).process
    assert second[name]["output_schema"] == {"label": "topic", "score": "confidence"}
    assert first[name]["output_schema"] == {"label": "topic"}
    second[name]["input_keys"].append("other")
    assert first[name]["input_keys"] == ["text"]


@pytest.mark.parametrize("action", ["run", "analyze"])
def test_cli_passes_initialized_configuration_to_public_action(action, monkeypatch):
    from unittest.mock import Mock

    from tools import analyze_data, process_data

    cli = process_data if action == "run" else analyze_data
    init = Mock(return_value=object())
    invoke = Mock()
    monkeypatch.setattr(cli, "init_configs", init)
    monkeypatch.setattr(recipe, action, invoke)
    cli.main()
    init.assert_called_once()
    invoke.assert_called_once_with(init.return_value)


def test_mandatory_step_parameters_are_checked_at_the_step(tmp_path, monkeypatch):
    from data_juicer.config.config import init_recipe_mapping
    from data_juicer.core.preflight import process_issues

    monkeypatch.chdir(tmp_path)
    raw = {"process": [{"llm_extract_mapper": {"input_keys": ["text"], "output_schema": {"label": "topic"}}}]}
    assert recipe.validate(raw)["status"] == "valid"
    assert process_issues(init_recipe_mapping(raw, load_configs_only=True).process) == []
    del raw["process"][0]["llm_extract_mapper"]["output_schema"]
    expected = recipe.validate(raw)["issues"]
    actual = [i.as_issue() for i in process_issues(init_recipe_mapping(raw, load_configs_only=True).process)]
    assert actual == expected
    assert expected[0]["path"] == "process[0].llm_extract_mapper.output_schema"


def test_analyze_preflight_rejects_bad_step_before_loading_data(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from data_juicer.core import preflight
    from data_juicer.core.data.dataset_builder import DatasetBuilder

    monkeypatch.chdir(tmp_path)
    check = Mock(wraps=preflight.process_issues)
    monkeypatch.setattr(preflight, "process_issues", check)
    load = Mock(side_effect=AssertionError("unexpected dataset load"))
    monkeypatch.setattr(DatasetBuilder, "load_dataset", load)
    data = {"work_dir": str(tmp_path), "process": [{"text_length_filter": {"min_len": "oops"}}]}
    with pytest.raises(preflight.PipelineConfigError) as exc:
        recipe.analyze(data)
    check.assert_called_once()
    load.assert_not_called()
    assert [i.as_issue() for i in exc.value.errors] == recipe.validate(data)["issues"]


def test_cross_field_errors_match_execution_before_setup(tmp_path):
    data = {
        "op_fusion": True,
        "fusion_strategy": "missing",
        "work_dir": str(tmp_path / "{job_id}" / "logs"),
    }
    result = recipe.validate(data)
    assert {i["path"] for i in result["issues"]} == {"fusion_strategy", "work_dir"}
    with pytest.raises(NotImplementedError) as error:
        recipe.run(data)
    assert str(error.value) == next(i["message"] for i in result["issues"] if i["path"] == "fusion_strategy")
    assert not list(tmp_path.iterdir())


class RecipeComputeFlowValidationTest(DataJuicerTestCaseBase):
    def test_compute_flow_issue_matches_execution(self):
        cases = [
            ({"workers": 0}, "compute_flow.workers"),
            ({"ewma_alpha": 0}, "compute_flow.ewma_alpha"),
            ({"auto_plan": False}, "compute_flow"),
        ]
        for options, path in cases:
            with self.subTest(options=options):
                data = {"executor_type": "ray", "compute_flow": {"enabled": True, **options}}
                (issue,) = recipe.validate(data)["issues"]
                self.assertEqual(issue["path"], path)
                with self.assertRaises(ValueError) as error:
                    recipe.run(data)
                self.assertEqual(str(error.exception), issue["message"])

    def test_adaptive_probe_rejected_before_setup(self):
        from data_juicer.core.elasticjuicer.compute_flow import compute_flow_config
        from data_juicer.core.executor.ray_gpu_resources import make_gpu_probe

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data = {
                "executor_type": "ray_partitioned",
                "work_dir": str(tmp_path / "job"),
                "partition": {"gpu_probe_oom_policy": "adaptive"},
            }
            with self.assertRaisesRegex(ValueError, "elastic_juicer_adaptive_batching") as error:
                make_gpu_probe(data, tmp_path, data["partition"], compute_flow_config(data))
            report = recipe.validate(data)
            self.assertEqual(report["status"], "invalid")
            (issue,) = report["issues"]
            self.assertEqual(issue["path"], "partition.gpu_probe_oom_policy")
            self.assertEqual(issue["message"], str(error.exception))
            with self.assertRaises(ValueError) as error:
                recipe.run(data)
            self.assertEqual(str(error.exception), issue["message"])
            self.assertEqual(list(tmp_path.iterdir()), [])

    def test_adaptive_probe_allowed_when_supported_or_unused(self):
        cases = [
            {"elastic_juicer_adaptive_batching": True},
            {"compute_flow": {"enabled": True}},
            {"partition": {"gpu_preflight_enabled": False, "gpu_probe_oom_policy": "adaptive"}},
            {"executor_type": "ray"},
            {"executor_type": "default"},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                data = {"executor_type": "ray_partitioned", "partition": {"gpu_probe_oom_policy": "adaptive"}, **overrides}
                self.assertEqual(recipe.validate(data), {"status": "valid", "issues": []})


def test_empty_work_dir_still_resolves_job_directories():
    from data_juicer.config.config import resolve_recipe_config

    cfg = resolve_recipe_config(build_base_parser(), {"work_dir": "", "job_id": "run1"})
    assert Path(cfg.work_dir) == Path("run1")
    assert Path(cfg.event_log_dir) == Path("run1/logs")
    assert Path(cfg.checkpoint_dir) == Path("run1/checkpoints")


def test_global_resolution_matches_cli_overrides_and_runs_once(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from data_juicer.config import config

    path = tmp_path / "recipe.yaml"
    path.write_text("op_fusion: false\nfusion_strategy: GREEDY\npartition: {mode: manual, size: 12}\n")
    check = Mock(wraps=config._normalize_recipe_config)
    monkeypatch.setattr(config, "_normalize_recipe_config", check)
    monkeypatch.chdir(tmp_path)
    cfg = config.init_configs(["--config", str(path), "--op_fusion=true"], load_configs_only=True)
    check.assert_called_once()
    issues = []
    preview = config.resolve_recipe_config(
        build_base_parser(),
        {"op_fusion": True, "fusion_strategy": "GREEDY", "partition": {"mode": "manual", "size": 12}},
        issues=issues,
    )
    assert not issues
    assert cfg.fusion_strategy == preview.fusion_strategy == "greedy"
    assert cfg.partition.as_dict() == preview.partition.as_dict()


@pytest.mark.parametrize("action", [recipe.run, recipe.analyze])
def test_python_parse_error_is_catchable_for_file_and_mapping(action, tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("np: 0\n")
    for source in (path, {"np": 0}):
        with pytest.raises(ArgumentError, match="np"):
            action(source)


def test_cli_keeps_nonzero_exit_on_invalid_recipe(tmp_path, monkeypatch):
    import sys

    from tools import process_data

    path = tmp_path / "bad.yaml"
    path.write_text("np: 0\n")
    monkeypatch.setattr(sys, "argv", ["dj-process", "--config", str(path)])
    with pytest.raises(SystemExit) as error:
        process_data.main()
    assert error.value.code == 2


def test_static_errors_precede_job_setup(tmp_path):
    data = {"work_dir": str(tmp_path / "job"), "export_path": "out/{experiment}.jsonl"}
    (issue,) = recipe.validate(data)["issues"]
    assert issue["path"] == "export_path"
    with pytest.raises(ValueError) as error:
        recipe.run(data)
    assert str(error.value) == issue["message"]
    assert not list(tmp_path.iterdir())


def test_direct_executor_rechecks_current_process(tmp_path, monkeypatch):
    from data_juicer.config.config import init_recipe_mapping
    from data_juicer.core.executor.default_executor import DefaultExecutor
    from data_juicer.core.preflight import PipelineConfigError

    monkeypatch.chdir(tmp_path)
    cfg = init_recipe_mapping({"work_dir": str(tmp_path)}, load_configs_only=True)
    cfg.process = [{"text_length_filter": {"min_len": {"class_path": "x.Y"}}}]
    (issue,) = recipe.validate({"process": cfg.process})["issues"]
    assert issue["code"] == "invalid_value"
    with pytest.raises(PipelineConfigError) as error:
        DefaultExecutor(cfg).run()
    assert error.value.errors[0].as_issue() == issue


def test_sampling_uses_strategy_weights(monkeypatch):
    from jsonargparse import Namespace

    from data_juicer.core.data.dataset_builder import DatasetBuilder
    from data_juicer.core.data.load_strategy import (
        DataLoadStrategyRegistry,
        DefaultLocalDataLoadStrategy,
    )

    class WeightedStrategy(DefaultLocalDataLoadStrategy):
        def __init__(self, ds_config, cfg):
            super().__init__(ds_config, cfg)
            self.weight = 1 if ds_config["path"] == "b" else 0

    monkeypatch.setattr(DataLoadStrategyRegistry, "get_strategy_class", lambda *args: WeightedStrategy)
    dataset = {"max_sample_num": 1, "configs": [{"type": "local", "path": path, "weight": 0} for path in ("a", "b")]}
    assert recipe.validate({"dataset": dataset}) == {"status": "valid", "issues": []}
    builder = DatasetBuilder(Namespace(dataset=dataset))
    assert builder.weights == [0, 1]
    assert builder.sample_numbers == [0, 1]


@pytest.mark.parametrize("dotted", [False, True])
def test_operator_overrides_share_parser_fields_and_step_precedence(tmp_path, monkeypatch, dotted):
    from data_juicer.config.config import init_recipe_mapping
    from data_juicer.core.preflight import process_issues

    monkeypatch.chdir(tmp_path)
    op = "text_length_filter"
    defaults = {f"{op}.min_len": 20} if dotted else {op: {"min_len": 20}}
    data = {**defaults, "process": [{op: None}, {op: {"min_len": 5}}]}
    assert recipe.validate(data) == {"status": "valid", "issues": []}
    steps = init_recipe_mapping(data, load_configs_only=True).process
    assert [step[op]["min_len"] for step in steps] == [20, 5]
    assert not process_issues(steps)


@pytest.mark.parametrize("source", ["step", "top_level", "cli"])
@pytest.mark.parametrize("bound", ["min_value", "max_value"])
def test_exact_numeric_filter_overrides(tmp_path, source, bound):
    from data_juicer.config.config import init_configs
    from data_juicer.ops.load import load_ops
    from data_juicer.utils.constant import Fields

    op = "specified_numeric_field_filter"
    cutoff = 1_700_000_000_000_000_001
    step = {"field_key": "timestamp_ns"}
    data = {"process": [{op: step}]}
    path = tmp_path / "recipe.yaml"
    args = ["--config", str(path)]
    if source == "step":
        step[bound] = cutoff
    elif source == "top_level":
        data[op] = {bound: cutoff}
    else:
        args += [f"--{op}.{bound}", str(cutoff)]
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = init_configs(args, load_configs_only=True)
    numeric_filter = load_ops(cfg.process)[0]
    stats = [{"timestamp_ns": cutoff + offset} for offset in (-1, 0, 1)]
    keep = list(numeric_filter.process_batched({Fields.stats: stats}))
    assert keep == ([False, True, True] if bound == "min_value" else [True, True, False])


def test_numeric_filter_bounds_keep_fractional_values_and_reject_step_strings(tmp_path):
    from data_juicer.config.config import init_configs

    op = "specified_numeric_field_filter"
    path = tmp_path / "recipe.yaml"
    path.write_text(f"process:\n  - {op}: {{field_key: score}}\n", encoding="utf-8")
    args = ["--config", str(path), f"--{op}.min_value=-0.25", f"--{op}.max_value=1.2e3"]
    params = init_configs(args, load_configs_only=True).process[0][op]
    assert (params["min_value"], params["max_value"]) == (-0.25, 1200.0)
    assert recipe.validate({"process": [{op: {"min_value": "5"}}]})["status"] == "invalid"


@pytest.mark.parametrize(
    ("backend", "fields", "path"),
    [
        (
            "ray",
            {"dataset": {"configs": [{"type": "remote", "source": "huggingface", "path": "org/data"}]}},
            "dataset.configs[0]",
        ),
        ("ray", {"dataset": {"configs": [{"type": "local", "path": x} for x in ("a", "b")]}}, "dataset.configs"),
        (
            "default",
            {"dataset": {"configs": [{"type": "remote", "source": "s3", "path": "./a"}]}},
            "dataset.configs[0].path",
        ),
        (
            "ray",
            {"dataset": {"configs": [{"type": "remote", "source": "hdfs", "path": "./a"}]}},
            "dataset.configs[0].path",
        ),
    ],
)
def test_input_errors_match_builder_before_io(tmp_path, monkeypatch, backend, fields, path):
    from jsonargparse import Namespace

    from data_juicer.core.data.config_validator import ConfigValidationError
    from data_juicer.core.data.dataset_builder import DatasetBuilder

    monkeypatch.chdir(tmp_path)
    report = recipe.validate({"executor_type": backend, **fields})
    assert report["status"] == "invalid"
    (issue,) = report["issues"]
    assert issue["path"] == path
    with pytest.raises((ValueError, ConfigValidationError)) as error:
        DatasetBuilder(Namespace(**fields), executor_type=backend)
    assert str(error.value) == issue["message"]


def test_dataset_path_backend_is_resolved_at_execution(tmp_path, monkeypatch):
    from jsonargparse import Namespace

    from data_juicer.core.data.dataset_builder import DatasetBuilder

    monkeypatch.chdir(tmp_path)
    data = {"executor_type": "ray", "dataset_path": "org/data"}
    assert recipe.validate(data) == {"status": "valid", "issues": []}
    with pytest.raises(ValueError, match="No data load strategy"):
        DatasetBuilder(Namespace(**data), "ray")
    (tmp_path / "org" / "data").mkdir(parents=True)
    assert DatasetBuilder(Namespace(**data), "ray").load_strategies[0].ds_config["type"] == "local"


def test_ray_checks_only_sources_allocated_samples():
    from jsonargparse import Namespace

    from data_juicer.core.data.dataset_builder import DatasetBuilder

    dataset = {"max_sample_num": 1, "configs": [{"type": "local", "path": x} for x in ("a", "b")]}
    assert recipe.validate({"executor_type": "ray", "dataset": dataset}) == {"status": "valid", "issues": []}
    assert DatasetBuilder(Namespace(dataset=dataset), "ray").sample_numbers == [1, 0]


@pytest.mark.parametrize(
    "executor, allowed, rejected",
    [
        ("default", "document_deduplicator", "ray_document_deduplicator"),
        ("ray", "ray_document_deduplicator", "document_deduplicator"),
        ("ray_partitioned", "ray_document_deduplicator", "document_deduplicator"),
    ],
)
def test_executor_support_matches_search_and_early_preflight(executor, allowed, rejected):
    from data_juicer import ops
    from data_juicer.core.preflight import PipelineConfigError, pre_instantiation_check

    names = ops.search(executor_type=executor)
    assert allowed in names and rejected not in names
    assert ops.search(
        "^(ray_)?document_deduplicator$", mode="regex", fields=["name"], executor_type=executor, top_k=1
    ) == [allowed]
    data = {"process": [{"text_length_filter": {}}, {allowed: {}}]}
    if executor != "default":
        data["executor_type"] = executor
    assert recipe.validate(data)["status"] == "valid"
    data["process"][1] = {rejected: {}}
    result = recipe.validate(data)
    assert result["status"] == "invalid"
    (issue,) = result["issues"]
    assert issue["code"] == "unsupported_executor"
    assert issue["path"] == f"process[1].{rejected}"
    with pytest.raises(PipelineConfigError) as exc:
        pre_instantiation_check(data["process"], executor_type=executor)
    assert exc.value.errors[0].as_issue() == issue


def test_analysis_skips_incompatible_non_stats_operator():
    data = {"executor_type": "ray", "process": [{"document_deduplicator": {}}]}
    result = recipe.validate(data, operation="analysis")
    assert result["status"] == "valid"
    assert [issue["code"] for issue in result["issues"]] == ["analysis_operator_skipped"]


@pytest.mark.parametrize("name", ["image_size_filter", "audio_size_filter"])
def test_size_bounds_checked_before_execution(name):
    result = recipe.validate({"process": [{name: {"min_size": "1B"}}]})
    assert result["status"] == "invalid"
    assert any(i["path"].endswith(".min_size") for i in result["issues"])
    assert recipe.validate({"process": [{name: {"min_size": "1"}}]})["status"] == "valid"


def test_inspected_columns_and_export_defaults():
    body = {"process": [{"image_size_filter": {}}]}
    report = recipe.validate(body, input_columns=[[], ["image"]], include_details=True)
    assert report["status"] == "valid"
    assert report["issues"][0]["path"] == "input_columns[1]"
    assert report["issues"][0]["severity"] == "warning"
    assert report["export"]["keep_stats_in_res_ds"] is False
    for keys in ([], "image", "image.caption"):
        body.update(text_keys=keys, keep_stats_in_res_ds=True)
        report = recipe.validate(body, input_columns=[["image"]], include_details=True)
        assert not report["issues"]
        assert report["export"]["keep_stats_in_res_ds"] is True
