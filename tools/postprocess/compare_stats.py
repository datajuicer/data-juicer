"""Streaming offline comparison for Data-Juicer ``*_stats.jsonl`` / ``.jsonl.gz`` exports."""

import argparse
import gzip
import json
import math
import sys
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_STATS_FIELD = "__dj__stats__"
EXIT_OK, EXIT_REGRESSION, EXIT_INPUT_ERROR = 0, 1, 2
_MISSING, _INVALID = object(), object()
_REL_TOL = 1e-12
LimitSpec = Mapping[str, Any] | Sequence[tuple[str, Any]] | None


class StatsInputError(ValueError):
    """Raised when CLI arguments or JSONL inputs are invalid."""


def _zero(val: float) -> float:
    return 0.0 if val == 0.0 else val


@dataclass
class MetricAccumulator:
    """Constant-memory accumulator using exponent-scaled compensated summation."""

    valid_count: int = 0
    missing_count: int = 0
    non_finite_count: int = 0
    invalid_count: int = 0
    _sum: float = 0.0
    _comp: float = 0.0
    _exp_shift: int = 0

    def add(self, value: Any) -> None:
        if value is _MISSING or value is None:
            self.missing_count += 1
            return
        if value is _INVALID or isinstance(value, bool) or not isinstance(value, (int, float)):
            self.invalid_count += 1
            return
        try:
            fval = float(value)
        except OverflowError:
            fval = math.inf
        if not math.isfinite(fval):
            self.non_finite_count += 1
            return
        self.valid_count += 1
        if self._sum == 0.0 and self._comp == 0.0:
            self._exp_shift = 0
        while True:
            xs = math.ldexp(fval, -self._exp_shift)
            t = self._sum + xs
            if math.isfinite(t):
                cd = (self._sum - t) + xs if abs(self._sum) >= abs(xs) else (xs - t) + self._sum
                nc = self._comp + cd
                if math.isfinite(nc) and math.isfinite(t + nc):
                    self._sum, self._comp = t, nc
                    return
            step = max(1, max(math.frexp(v)[1] for v in (xs, self._sum, self._comp)) - 900)
            self._exp_shift += step
            self._sum, self._comp = math.ldexp(self._sum, -step), math.ldexp(self._comp, -step)

    def summarize(self) -> dict[str, Any]:
        n = self.valid_count
        total = n + self.missing_count + self.non_finite_count + self.invalid_count
        if n:
            mean = _zero(math.ldexp(self._sum / n, self._exp_shift) + math.ldexp(self._comp / n, self._exp_shift))
        else:
            mean = None
        return {
            "total_rows": total,
            "valid_count": n,
            "missing_count": self.missing_count,
            "non_finite_count": self.non_finite_count,
            "invalid_count": self.invalid_count,
            "coverage": _zero(n / total) if total > 0 else None,
            "mean": mean,
        }


def _norm_metric(raw: str, stats_field: str) -> str:
    name = raw.strip()
    if stats_field and name.startswith(f"{stats_field}."):
        name = name[len(stats_field) + 1 :]
    if not name or any(not part for part in name.split(".")):
        raise StatsInputError(f"Invalid metric name: {raw!r}.")
    return name


def _parse_limits(metrics: Sequence[str], raw: LimitSpec, stats_field: str, label: str) -> dict[str, float]:
    metric_set = set(metrics)
    items: Any = () if raw is None else (raw.items() if isinstance(raw, Mapping) else raw)
    parsed: dict[str, float] = {}
    for raw_metric, raw_limit in items:
        name = _norm_metric(str(raw_metric), stats_field)
        if name not in metric_set:
            raise StatsInputError(f"{label} references metric {raw_metric!r} which is not in --metrics.")
        if name in parsed:
            raise StatsInputError(f"Duplicate {label} for metric {name!r}.")
        try:
            val = float(raw_limit) if not isinstance(raw_limit, bool) else -1.0
        except (ValueError, TypeError, OverflowError) as exc:
            raise StatsInputError(f"Invalid float for {label}[{name}]: {raw_limit!r}.") from exc
        if not math.isfinite(val) or val < 0.0:
            raise StatsInputError(f"Invalid value for {label}[{name}]: {raw_limit!r} (must be finite and >= 0).")
        parsed[name] = _zero(val)
    return parsed


def _resolve_paths(paths: Sequence[str | Path]) -> list[Path]:
    if isinstance(paths, (str, bytes, Path)) or not paths:
        raise StatsInputError("At least one explicit input file path must be provided.")
    resolved: list[Path] = []
    for raw in paths:
        text = str(raw).strip()
        if not text:
            raise StatsInputError("Input file path must not be empty.")
        path = Path(text)
        if not path.exists() or path.is_dir() or not path.is_file():
            kind = "directory" if path.is_dir() else ("missing path" if not path.exists() else "non-regular file")
            raise StatsInputError(f"Expected an existing stats file, got {kind}: {path}")
        if not path.name.lower().endswith((".jsonl", ".jsonl.gz")):
            raise StatsInputError(f"Unsupported file type (use .jsonl or .jsonl.gz): {path}")
        resolved.append(path)
    return resolved


def _iter_records(paths: Sequence[Path]) -> Iterator[dict[str, Any]]:
    for path in paths:
        is_gz = path.name.lower().endswith(".gz")
        try:
            if is_gz and path.stat().st_size == 0:
                raise StatsInputError(f"{path}: empty or invalid gzip file")
            with (gzip.open if is_gz else open)(path, "rt", encoding="utf-8-sig") as handle:
                for line_no, raw_line in enumerate(handle, start=1):
                    chunk = raw_line.strip()
                    if not chunk:
                        continue
                    try:
                        record = json.loads(chunk)
                    except json.JSONDecodeError as exc:
                        raise StatsInputError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
                    if not isinstance(record, dict):
                        raise StatsInputError(f"{path}:{line_no}: expected JSON object, got {type(record).__name__}")
                    yield record
        except StatsInputError:
            raise
        except (UnicodeDecodeError, gzip.BadGzipFile, EOFError, zlib.error, OSError) as exc:
            raise StatsInputError(f"{path}: failed to read JSONL ({type(exc).__name__})") from exc


def _extract_value(record: Mapping[str, Any], metric: str, stats_field: str) -> Any:
    if stats_field:
        if stats_field not in record or record[stats_field] is None:
            return _MISSING
        container = record[stats_field]
        if not isinstance(container, Mapping):
            return _INVALID
    else:
        container = record
    if metric in container:
        return container[metric]
    parts = metric.split(".")
    for i in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:i])
        if prefix in container and isinstance(container[prefix], Mapping):
            found = _extract_value(container[prefix], ".".join(parts[i:]), "")
            if found is not _MISSING:
                return found
    return _MISSING


def _exceeds(observed: float, limit: float) -> bool:
    return observed > limit and not math.isclose(observed, limit, rel_tol=_REL_TOL, abs_tol=0.0)


def compare_stats_files(
    baseline_paths: Sequence[str | Path],
    candidate_paths: Sequence[str | Path],
    metrics: Sequence[str],
    stats_field: str = DEFAULT_STATS_FIELD,
    max_abs_diff: LimitSpec = None,
    max_coverage_drop: LimitSpec = None,
) -> dict[str, Any]:
    """Stream explicit baseline/candidate stats files and emit a JSON-serializable report."""
    if not isinstance(stats_field, str) or (stats_field and not stats_field.strip()):
        raise StatsInputError("Invalid --stats_field: pass '' for top-level fields or a non-empty field name.")
    field = stats_field.strip()
    if isinstance(metrics, (str, bytes)) or not metrics:
        raise StatsInputError("At least one metric name must be provided via --metrics.")
    resolved = list(dict.fromkeys(_norm_metric(str(m), field) for m in metrics))
    abs_limits = _parse_limits(resolved, max_abs_diff, field, "--max_abs_diff")
    cov_limits = _parse_limits(resolved, max_coverage_drop, field, "--max_coverage_drop")
    b_files, c_files = _resolve_paths(baseline_paths), _resolve_paths(candidate_paths)

    def _scan(files: Sequence[Path]) -> tuple[int, dict[str, MetricAccumulator]]:
        accs = {m: MetricAccumulator() for m in resolved}
        rows = 0
        for record in _iter_records(files):
            rows += 1
            for metric in resolved:
                accs[metric].add(_extract_value(record, metric, field))
        return rows, accs

    (b_rows, b_accs), (c_rows, c_accs) = _scan(b_files), _scan(c_files)
    metrics_report, all_failures = {}, []
    for metric in resolved:
        b_sum, c_sum = b_accs[metric].summarize(), c_accs[metric].summarize()
        b_cov, c_cov, b_mean, c_mean = b_sum["coverage"], c_sum["coverage"], b_sum["mean"], c_sum["mean"]
        cov_delta = _zero(c_cov - b_cov) if (b_cov is not None and c_cov is not None) else None
        mean_diff = abs_diff = rel_diff = None
        if b_mean is not None and c_mean is not None:
            if math.isfinite(raw := c_mean - b_mean):
                mean_diff, abs_diff = _zero(raw), abs(raw)
            if b_mean != 0.0:
                b_abs = abs(b_mean)
                rel = mean_diff / b_abs if mean_diff is not None else c_mean / b_abs - math.copysign(1.0, b_mean)
                rel_diff = _zero(rel) if math.isfinite(rel) else None
        max_abs, max_cov = abs_limits.get(metric), cov_limits.get(metric)
        failures: list[str] = []
        checks = (
            ("max_abs_diff", abs_diff, max_abs, "abs_mean_diff"),
            ("max_coverage_drop", None if cov_delta is None else -cov_delta, max_cov, "coverage_drop"),
        )
        for name, obs, lim, label in checks:
            if lim is None:
                continue
            if obs is None:
                ovf = name == "max_abs_diff" and b_mean is not None and c_mean is not None
                failures.append(f"{metric}: {label} {'overflowed' if ovf else 'unavailable'} for {name}={lim}")
            elif _exceeds(obs, lim):
                failures.append(f"{metric}: {label}={obs:.6g} exceeds {name}={lim}")
        thresholds = {k: v for k, v in (("max_abs_diff", max_abs), ("max_coverage_drop", max_cov)) if v is not None}
        diff = dict(coverage_delta=cov_delta, mean_diff=mean_diff, abs_mean_diff=abs_diff, relative_mean_diff=rel_diff)
        all_failures.extend(failures)
        metrics_report[metric] = dict(
            baseline=b_sum, candidate=c_sum, diff=diff, thresholds=thresholds, passed=not failures, failures=failures
        )

    return dict(
        passed=not all_failures,
        stats_field=field,
        baseline=dict(total_rows=b_rows),
        candidate=dict(total_rows=c_rows),
        metrics=metrics_report,
        failures=all_failures,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream explicit Data-Juicer *_stats.jsonl/.jsonl.gz files and emit a JSON diff to stdout."
    )
    parser.add_argument("--baseline", nargs="+", action="extend", required=True, help="Baseline stats file(s).")
    parser.add_argument("--candidate", nargs="+", action="extend", required=True, help="Candidate stats file(s).")
    parser.add_argument("--metrics", nargs="+", action="extend", required=True, help="Metric name(s) to compare.")
    parser.add_argument("--stats_field", default=DEFAULT_STATS_FIELD, help="Stats container ('' for top-level).")
    parser.add_argument("--max_abs_diff", nargs="+", action="extend", default=[], metavar="M=V", help="Max |diff|.")
    parser.add_argument("--max_coverage_drop", nargs="+", action="extend", default=[], metavar="M=V", help="Max drop.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 (pass/report), 1 (threshold failure), or 2 (input/config error)."""
    args = parse_args(argv)

    def _pairs(specs: Sequence[str], flag: str) -> list[tuple[str, str]]:
        out = []
        for spec in specs:
            lhs, sep, rhs = spec.partition("=")
            if not (sep and lhs.strip() and rhs.strip()):
                raise StatsInputError(f"Invalid {flag} {spec!r}: expected METRIC=VALUE.")
            out.append((lhs.strip(), rhs.strip()))
        return out

    try:
        abs_p = _pairs(args.max_abs_diff, "--max_abs_diff")
        cov_p = _pairs(args.max_coverage_drop, "--max_coverage_drop")
        report = compare_stats_files(args.baseline, args.candidate, args.metrics, args.stats_field, abs_p, cov_p)
        rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    except StatsInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    print(rendered)
    return EXIT_OK if report["passed"] else EXIT_REGRESSION


if __name__ == "__main__":
    sys.exit(main())
