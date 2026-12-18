"""Read registered configuration options on demand."""

import inspect
from copy import deepcopy
from typing import Any

from data_juicer.utils.parameter_description import describe_parameters, type_name


def _parameters(rules):
    required = rules.get("required_fields", ())
    defaults = rules.get("defaults", {})
    types = rules.get("field_types", {})
    checks = rules.get("custom_validators", {})
    keys = set(required).union(rules.get("optional_fields", ()), defaults, types, checks)
    parameters = {}
    for key in sorted(keys):
        hint = types.get(key, type(defaults[key]) if defaults.get(key) is not None else Any)
        field = {"required": key in required, "type": type_name(hint)}
        if key in defaults:
            field["default"] = deepcopy(defaults[key])
        if key in checks:
            check = checks[key]
            field["constraint"] = inspect.getdoc(check) or getattr(check, "__name__", "custom")
        parameters[key] = field
    return parameters


def dataset_types():
    from data_juicer.core.data.load_strategy import DataLoadStrategyRegistry

    options = {}
    for key, strategy in DataLoadStrategyRegistry._strategies.items():
        rules = strategy.CONFIG_VALIDATION_RULES
        parameters = _parameters(rules)
        if hasattr(strategy, "DEFAULT_WEIGHT"):
            parameters.setdefault("weight", {"required": False, "type": "float", "default": strategy.DEFAULT_WEIGHT})
        options.setdefault(key.data_type, []).append(
            {
                "executor": key.executor_type,
                "source": key.data_source,
                "implemented": strategy.implemented,
                "class_name": strategy.__name__,
                "description": inspect.getdoc(strategy) or "",
                "required_fields": list(rules.get("required_fields", ())),
                "optional_fields": list(rules.get("optional_fields", ())),
                "field_types": {name: type_name(hint) for name, hint in rules.get("field_types", {}).items()},
                "parameters": parameters,
            }
        )
    return options


def formatters():
    from data_juicer.format.formatter import FORMATTERS

    return {
        name: {
            "parameters": describe_parameters(cls.__init__),
            "description": inspect.getdoc(cls) or "",
            "suffixes": sorted(getattr(cls, "SUFFIXES", ())),
        }
        for name, cls in FORMATTERS.modules.items()
    }


def validators():
    from data_juicer.core.data.data_validator import DataValidatorRegistry

    options = {}
    for name, cls in DataValidatorRegistry._validators.items():
        parameters = _parameters(getattr(cls, "CONFIG_VALIDATION_RULES", {}))
        if "field_types" in parameters and hasattr(cls, "TYPE_NAME_MAPPING"):
            parameters["field_types"]["value_options"] = sorted(cls.TYPE_NAME_MAPPING)
        options[name] = {"description": inspect.getdoc(cls) or "", "parameters": parameters}
    return options


def executors(names):
    from data_juicer.core import ExecutorFactory, Exporter, RayExporter
    from data_juicer.core.data.dataset_builder import data_backend
    from data_juicer.recipe import _analyzer_class

    details = {}
    for name in names:
        backend = data_backend(name)
        executor = ExecutorFactory.create_executor(name)
        analyzer = _analyzer_class(name)
        details[name] = {
            "data_backend": backend,
            "export_types": sorted(RayExporter._SUPPORTED_FORMATS if backend == "ray" else Exporter._router()),
            "process": {"class_name": executor.__name__, "run_options": describe_parameters(executor.run)},
            "analyze": {"class_name": analyzer.__name__, "run_options": describe_parameters(analyzer.run)},
        }
    return details
