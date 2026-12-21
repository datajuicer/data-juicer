"""Explicit standalone and Ray Lance source with per-dataset scan options."""

from data_juicer.core.data import DJDataset
from data_juicer.core.data.load_strategy import (
    DataLoadStrategyRegistry,
    DefaultDataLoadStrategy,
    RayDataLoadStrategy,
)
from data_juicer.format.lance_formatter import LanceFormatter
from data_juicer.utils.lance_utils import (
    LANCE_READ_OPTION_KEYS,
    validate_lance_input,
    validate_lance_read_options,
)


@DataLoadStrategyRegistry.register(executor_type="default", data_type="lance", data_source="*")
class DefaultLanceDataLoadStrategy(DefaultDataLoadStrategy):
    CONFIG_VALIDATION_RULES = {
        "required_fields": ["path"],
        "optional_fields": [*sorted(LANCE_READ_OPTION_KEYS), "weight", "text_keys", "suffixes", "source"],
        "field_types": {"path": str},
        "custom_validators": {},
    }

    def validate_config(self, ds_config):
        super().validate_config(ds_config)
        options = {
            k: v for k, v in ds_config.items() if k not in {"path", "type", "source", "weight", "text_keys", "suffixes"}
        }
        validate_lance_read_options(options)
        validate_lance_input(ds_config["path"])

    def load_data(self, **kwargs) -> DJDataset:
        num_proc = kwargs.pop("num_proc", 1)
        kwargs.setdefault("text_keys", getattr(self.cfg, "text_keys", ["text"]))
        kwargs.setdefault("suffixes", getattr(self.cfg, "suffixes", None))
        for key in LANCE_READ_OPTION_KEYS | {"text_keys", "suffixes"}:
            if key in self.ds_config:
                kwargs[key] = self.ds_config[key]
        add_suffix = any("suffix_filter" in op for op in getattr(self.cfg, "process", []))
        formatter = LanceFormatter(self.ds_config["path"], add_suffix=add_suffix, **kwargs)
        return formatter.load_dataset(num_proc=num_proc, global_cfg=self.cfg)


RAY_READ_OPTIONS = {
    "override_num_blocks",
    "parallelism",
    "concurrency",
    "scanner_options",
    "ray_remote_args",
    "num_cpus",
    "num_gpus",
    "memory",
}


RAY_LANCE_OPTIONS = LANCE_READ_OPTION_KEYS | RAY_READ_OPTIONS


def ray_lance_options(cfg, ds_config, kwargs):
    defaults = getattr(cfg, "load_dataset_kwargs", None) or {}
    return {
        key: value
        for layer in (defaults, ds_config, kwargs)
        for key, value in layer.items()
        if key in RAY_LANCE_OPTIONS and value is not None
    }


@DataLoadStrategyRegistry.register(executor_type="ray", data_type="lance", data_source="*")
class RayLanceDataLoadStrategy(RayDataLoadStrategy):
    CONFIG_VALIDATION_RULES = {
        "required_fields": ["path"],
        "optional_fields": [*sorted(RAY_LANCE_OPTIONS), "weight", "source"],
        "field_types": {"path": str},
        "custom_validators": {},
    }

    def validate_config(self, ds_config):
        super().validate_config(ds_config)
        validate_lance_input(ds_config["path"])
        validate_lance_read_options(
            {k: v for k, v in ds_config.items() if k not in RAY_READ_OPTIONS | {"path", "source", "weight", "type"}}
        )

    def load_data(self, **kwargs):
        from data_juicer.core.data.ray_dataset import RayDataset

        path = self.ds_config["path"]
        data = RayDataset.read_lance(path, **ray_lance_options(self.cfg, self.ds_config, kwargs))
        return RayDataset(data, dataset_path=path, cfg=self.cfg)
