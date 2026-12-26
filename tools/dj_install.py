"""Install dependencies of the configured operators using the public recipe API."""

import json
import subprocess
import sys

from data_juicer import recipe
from data_juicer.config import init_configs


def main():
    # Preserve the CLI parser's overrides and trusted plugin loading, without creating a job.
    cfg = init_configs(load_configs_only=True)
    try:
        report = recipe.install(cfg)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"dj-install: {exc}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
