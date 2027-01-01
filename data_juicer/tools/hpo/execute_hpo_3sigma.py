import argparse
import copy
import json
import math
import sys
from numbers import Real

import yaml
from jsonargparse import Namespace, namespace_to_dict
from loguru import logger

from data_juicer.config import init_configs
from data_juicer.core import Analyzer, DefaultExecutor
from data_juicer.core.preflight import process_issues
from data_juicer.ops.base_op import Filter
from data_juicer.utils.constant import StatsKeys


def _parse_args(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--path_3sigma_recipe", "--path_k_sigma_recipe", dest="path_k_sigma_recipe")
    return parser.parse_known_args(argv)


@logger.catch(reraise=True)
def main():
    args, dj_args = _parse_args(sys.argv[1:])

    # 1. analyze using the given initial recipe
    cfg = init_configs(args=dj_args)
    logger.info("Begin to analyze data using the given initial recipe")

    analyzer = Analyzer(cfg)
    dataset = analyzer.run()
    df = analyzer.overall_result

    # 2. adjust the hyper-parameters of the given recipe with k-sigma rule
    modify_recipe_k_sigma(cfg, df, args.path_k_sigma_recipe, dataset=dataset)

    # 3. process the data using the refined recipe
    logger.info("Begin to process the data with refined recipe")
    if cfg.executor_type == "default":
        executor = DefaultExecutor(cfg)
    elif cfg.executor_type == "ray":
        from data_juicer.core.executor.ray_executor import RayExecutor

        executor = RayExecutor(cfg)
    executor.run()


def _is_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _bound_args(args):
    """Return the arguments that may hold a numeric lower or upper bound."""
    return [
        name
        for name, value in args.items()
        if name.startswith(("min_", "max_"))
        and name not in Filter._BASE_PARAMS
        and (value is None or _is_number(value))
    ]


def _bound_stats_keys(bound_args, stats_keys):
    """Map each bound to the stats key it limits.

    A bound such as ``min_width`` limits the key ending with ``width``. When
    no bound names a key, the bounds of an OP with a single numeric stats key
    (e.g. ``min_len`` of ``average_line_length_filter``) limit that key.
    """
    matched = {}
    for name in bound_args:
        suffix = name[len("min_") :]
        keys = [key for key in stats_keys if key == suffix or key.endswith("_" + suffix)]
        if len(keys) == 1:
            matched[name] = keys[0]
    if not matched and len(stats_keys) == 1:
        matched = {name: stats_keys[0] for name in bound_args}
    return matched


def _accepted_bound(op_name, args, arg_name, value):
    """Return the bound in a form accepted by the parameter, or None.

    Integer parameters receive the bound rounded toward the kept range.
    """
    rounded = math.ceil(value) if arg_name.startswith("min_") else math.floor(value)
    for candidate in (rounded, value) if rounded == value else (value, rounded):
        issues = process_issues([{op_name: {**args, arg_name: candidate}}], resolve_classes=True)
        if all(issue.severity == "warning" for issue in issues):
            return candidate
    return None


def modify_recipe_k_sigma(cfg, df, path_k_sigma_recipe, k=3, dataset=None):
    # get the mapping from op_name to their mu and sigma
    mean_series = df[df.index == "mean"]
    stats_key_to_mean = mean_series.iloc[0, :].to_dict()
    std_series = df[df.index == "std"]
    stats_key_to_std = std_series.iloc[0, :].to_dict()
    op_name_to_stats_key = StatsKeys.get_access_log(dj_cfg=cfg, dataset=dataset)
    logger.info(f"Begin to modify the recipe with {k}-sigma rule")
    for i in range(len(cfg.process)):
        if isinstance(cfg.process[i], Namespace):
            cfg.process[i] = namespace_to_dict(cfg.process[i])
    original_process = copy.deepcopy(cfg.process)
    for process in cfg.process:
        op_name, args = list(process.items())[0]
        if op_name not in op_name_to_stats_key or not args:
            # skip the op such as `clean_email_mapper`
            continue
        if args.get("reversed_range"):
            logger.info(f"Skip op {op_name} because it keeps samples outside its range.")
            continue
        stats_keys = sorted(
            key
            for key in op_name_to_stats_key[op_name]
            if _is_number(stats_key_to_mean.get(key)) and _is_number(stats_key_to_std.get(key))
        )
        for arg_name, stats_key in _bound_stats_keys(_bound_args(args), stats_keys).items():
            mean, std = float(stats_key_to_mean[stats_key]), float(stats_key_to_std[stats_key])
            new_val = mean - k * std if arg_name.startswith("min_") else mean + k * std
            accepted = _accepted_bound(op_name, args, arg_name, new_val)
            if accepted is None:
                logger.warning(f"Keep {arg_name} of op {op_name} because it does not accept {new_val}.")
                continue
            new_val = accepted
            logger.info(
                f"Using {k}-sigma rule, for op {op_name}, "
                f"changed its para "
                f"{arg_name}={args[arg_name]} into "
                f"{arg_name}={new_val}"
            )
            args[arg_name] = new_val
    if path_k_sigma_recipe:
        recipe = _refined_recipe(cfg, original_process)
        if path_k_sigma_recipe.endswith(".yaml") or path_k_sigma_recipe.endswith(".yml"):
            with open(path_k_sigma_recipe, "w", encoding="utf-8") as fout:
                yaml.safe_dump(recipe, fout, allow_unicode=True, sort_keys=False)
        elif path_k_sigma_recipe.endswith(".json"):
            with open(path_k_sigma_recipe, "w", encoding="utf-8") as fout:
                json.dump(recipe, fout, ensure_ascii=False, indent=2)
        else:
            raise TypeError(
                f"Unrecognized output file type:"
                f" [{path_k_sigma_recipe}]. Should be one of the types"
                f' [".yaml", ".yml", ".json"].'
            )


def _refined_recipe(cfg, original_process):
    """Return the input recipe with the refined bounds in its process list.

    Settings resolved for the current job, such as its ID and work
    directory, are left out so that the recipe can start a new job.
    """
    recipe = {}
    if cfg.get("config"):
        with open(str(cfg.config[-1]), encoding="utf-8") as fin:
            recipe = yaml.safe_load(fin) or {}
    input_process = recipe.get("process") or []
    process = []
    for index, (original, refined) in enumerate(zip(original_process, cfg.process)):
        op_name, args = next(iter(refined.items()))
        given = input_process[index] if index < len(input_process) else None
        new_args = dict(given[op_name] or {}) if isinstance(given, dict) and op_name in given else {}
        new_args.update({name: value for name, value in (args or {}).items() if value != original[op_name].get(name)})
        process.append({op_name: new_args or None})
    recipe["process"] = process
    return recipe


if __name__ == "__main__":
    main()
