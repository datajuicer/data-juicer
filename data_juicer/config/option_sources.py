"""Read registered configuration options on demand."""

import inspect


def dataset_types():
    from data_juicer.core.data.load_strategy import DataLoadStrategyRegistry

    options = {}
    for key, strategy in DataLoadStrategyRegistry._strategies.items():
        rules = strategy.CONFIG_VALIDATION_RULES
        options.setdefault(key.data_type, []).append(
            {
                "executor": key.executor_type,
                "source": key.data_source,
                "implemented": strategy.implemented,
                "required_fields": [*rules.get("required_fields", ())],
                "optional_fields": [*rules.get("optional_fields", ())],
            }
        )
    return options


def formatters():
    from data_juicer.format.formatter import FORMATTERS

    return {
        name: {
            "parameters": [
                p.name
                for p in inspect.signature(cls.__init__).parameters.values()
                if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            ],
            "description": inspect.getdoc(cls) or "",
        }
        for name, cls in FORMATTERS.modules.items()
    }


def validators():
    from data_juicer.core.data.data_validator import DataValidatorRegistry

    return {name: inspect.getdoc(cls) or "" for name, cls in DataValidatorRegistry._validators.items()}
