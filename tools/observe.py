"""Read a DJ job directory from a separate process."""

import argparse
import json
import sys

from data_juicer import observe


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dj-observe", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for func in (observe.status, observe.events, observe.logs, observe.metrics, observe.traces):
        command = commands.add_parser(func.__name__, help=func.__doc__)
        command.add_argument("work_dir", help="Resolved job directory, including job_id")
        if func in (observe.events, observe.metrics, observe.traces):
            command.add_argument("--limit", type=int, default=argparse.SUPPRESS, help="Maximum records (1-1000)")
        if func is observe.events:
            command.add_argument("--after", help="Read forward from the cursor returned by a previous events call")
            command.add_argument("--kind", help="Event type or family, e.g. checkpoint")
        elif func is observe.traces:
            command.add_argument("--operator", help="Exact operator name")
        elif func is observe.logs:
            command.add_argument("--tail", type=int, default=50, help="Number of recent log lines (1-1000)")
            command.add_argument("--log-dir", help="Explicit event_log_dir if configured")
    args = vars(parser.parse_args(argv))
    query = getattr(observe, args.pop("command"))
    try:
        result = query(**args)
    except (OSError, EOFError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
