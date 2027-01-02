import datetime
import os
import traceback
from typing import Dict

from loguru import logger

from data_juicer import recipe
from data_juicer.config.config import init_recipe_mapping
from data_juicer.core.data.dataset_builder import data_backend

DEFAULT_OUTPUT_DIR = "./outputs"


def add_extra_cfg(dj_cfg: Dict) -> Dict:
    """Add extra dj config."""
    if not dj_cfg.get("export_path"):
        logger.info("export_path is not set, use default export_path")
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        dj_cfg["export_path"] = os.path.join(DEFAULT_OUTPUT_DIR, timestamp, "processed_data.jsonl")

    if not dj_cfg.get("np") or os.getenv("SERVER_TRANSPORT", "sse") == "stdio":
        dj_cfg["np"] = 1  # set num proc to be 1
        logger.warning(
            "Multiprocessing has been disabled.  "
            "It is only supported when the MCP server transport is "
            "not 'stdio' and 'np' is explicitly set. Setting 'np' to 1."
        )
    dj_cfg["open_monitor"] = False  # unable monitor to avoid multi proc

    return dj_cfg


def execute_op(dj_cfg: Dict):

    try:
        dj_cfg = add_extra_cfg(dj_cfg)
        logger.info(f"DJ config in MCP server: {str(dj_cfg)}")
        dj_cfg = init_recipe_mapping(dj_cfg)
        recipe.run(dj_cfg)
        return f"Result dataset is saved in: {dj_cfg['export_path']}"
    except Exception:
        error_msg = traceback.format_exc()
        return f"Occur error when executing Data-Juicer: {error_msg}"


def execute_analyze(dj_cfg: Dict):

    try:

        dj_cfg = add_extra_cfg(dj_cfg)
        logger.info(f"DJ analyzer config in MCP server: {str(dj_cfg)}")
        dj_cfg = init_recipe_mapping(dj_cfg, allow_auto=True)
        recipe.analyze(dj_cfg)
        if data_backend(dj_cfg.executor_type) == "ray":
            return f"Analysis complete. Configured export path: {dj_cfg.export_path}"
        analysis_path = os.path.join(dj_cfg["work_dir"], "analysis")
        return f"Analysis complete. " f"Analysis results (stats, figures) are saved in: {analysis_path}"
    except Exception:
        error_msg = traceback.format_exc()
        return f"Occur error when executing Data-Juicer Analyzer: {error_msg}"


if __name__ == "__main__":
    # Run in the server's interpreter, with a private result channel so that
    # prints from operators cannot become MCP protocol messages.
    import json
    import sys
    from pathlib import Path

    operation, reply = sys.argv[1:]
    cfg = None
    try:
        cfg = init_recipe_mapping(json.load(sys.stdin), allow_auto=operation == "analyze")
        entry = {"run": recipe.run, "analyze": recipe.analyze}[operation]
        entry(cfg)
        result = {"job_id": cfg.job_id, "work_dir": cfg.work_dir, "export_path": cfg.export_path}
    except Exception as exc:
        failure = {
            "error": str(exc),
            "error_type": type(exc).__name__,
            "stage": "configuration" if cfg is None else "execution",
        }
        if cfg is not None:
            failure.update(job_id=cfg.job_id, work_dir=cfg.work_dir)
        Path(reply).write_text(json.dumps(failure), encoding="utf-8")
        raise
    Path(reply).write_text(json.dumps(result), encoding="utf-8")
