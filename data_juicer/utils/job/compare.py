"""Compare two Data-Juicer job directories across recipe, operators, outputs, and media."""

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from data_juicer.utils.job.manifest import (
    DEFAULT_MEDIA_KEYS,
    _canonical_row_bytes,
    _extract_media_refs,
    _hash_local_file,
    _input_dir_from_dataset_path,
    _is_remote_uri,
    _iter_output_rows,
    _redacted_media_refs,
    _resolve_media_path,
    _resolve_output_files,
    manifest,
    strip_work_dir,
)

__all__ = ["compare"]

_IGNORED_TOP_LEVEL_CONFIG_KEYS = frozenset({"process", "work_dir", "job_id", "export_path", "backed_up_config_path"})


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _effective_ops(job_manifest: dict) -> list[dict]:
    recipe_process = job_manifest["recipe"]["process"]
    return recipe_process if recipe_process else job_manifest["operators"]


def _diff_params(args_a: dict, args_b: dict) -> dict[str, dict]:
    norm_a = strip_work_dir(args_a)
    norm_b = strip_work_dir(args_b)
    changes: dict[str, dict] = {}
    for key in sorted(set(norm_a) | set(norm_b)):
        in_a = key in norm_a
        in_b = key in norm_b
        if in_a and not in_b:
            changes[key] = {"a": norm_a[key], "b": None, "kind": "removed_in_b"}
        elif in_b and not in_a:
            changes[key] = {"a": None, "b": norm_b[key], "kind": "added_in_b"}
        elif norm_a[key] != norm_b[key]:
            changes[key] = {"a": norm_a[key], "b": norm_b[key], "kind": "modified"}
    return changes


def _compute_recipe_diff(manifest_a: dict, manifest_b: dict) -> dict:
    ops_a = _effective_ops(manifest_a)
    ops_b = _effective_ops(manifest_b)
    names_a = [op["operation_name"] for op in ops_a]
    names_b = [op["operation_name"] for op in ops_b]

    extra_in_b = Counter(names_b) - Counter(names_a)
    extra_in_a = Counter(names_a) - Counter(names_b)

    added_operators: list[dict] = []
    for idx, op in reversed(list(enumerate(ops_b))):
        name = op["operation_name"]
        if extra_in_b[name] > 0:
            added_operators.append({"operation_idx": idx, "operation_name": name, "op_args": op["op_args"]})
            extra_in_b[name] -= 1
    added_operators.reverse()

    removed_operators: list[dict] = []
    for idx, op in reversed(list(enumerate(ops_a))):
        name = op["operation_name"]
        if extra_in_a[name] > 0:
            removed_operators.append({"operation_idx": idx, "operation_name": name, "op_args": op["op_args"]})
            extra_in_a[name] -= 1
    removed_operators.reverse()

    common_budget_a = Counter(names_a) & Counter(names_b)
    common_a = []
    for name in names_a:
        if common_budget_a[name] > 0:
            common_a.append(name)
            common_budget_a[name] -= 1
    common_budget_b = Counter(names_a) & Counter(names_b)
    common_b = []
    for name in names_b:
        if common_budget_b[name] > 0:
            common_b.append(name)
            common_budget_b[name] -= 1
    reordered = common_a != common_b

    parameter_diffs: list[dict] = []
    for idx in range(min(len(ops_a), len(ops_b))):
        if ops_a[idx]["operation_name"] != ops_b[idx]["operation_name"]:
            continue
        changes = _diff_params(ops_a[idx]["op_args"], ops_b[idx]["op_args"])
        if changes:
            parameter_diffs.append(
                {
                    "operation_idx": idx,
                    "operation_name": ops_a[idx]["operation_name"],
                    "changes": changes,
                }
            )

    config_diffs: dict[str, dict] = {}
    cfg_a = manifest_a["recipe"]["config"]
    cfg_b = manifest_b["recipe"]["config"]
    if cfg_a and cfg_b:
        norm_cfg_a = {k: v for k, v in strip_work_dir(cfg_a).items() if k not in _IGNORED_TOP_LEVEL_CONFIG_KEYS}
        norm_cfg_b = {k: v for k, v in strip_work_dir(cfg_b).items() if k not in _IGNORED_TOP_LEVEL_CONFIG_KEYS}
        config_diffs = _diff_params(norm_cfg_a, norm_cfg_b)

    operators_equal = names_a == names_b and not parameter_diffs
    return {
        "equal": operators_equal and not config_diffs,
        "operators_equal": operators_equal,
        "reordered": reordered,
        "added_operators": added_operators,
        "removed_operators": removed_operators,
        "parameter_diffs": parameter_diffs,
        "config_diffs": config_diffs,
    }


def _compute_operator_diff(manifest_a: dict, manifest_b: dict) -> list[dict]:
    ops_a = manifest_a["operators"]
    ops_b = manifest_b["operators"]
    rows: list[dict] = []
    for idx in range(max(len(ops_a), len(ops_b))):
        op_a = ops_a[idx] if idx < len(ops_a) else None
        op_b = ops_b[idx] if idx < len(ops_b) else None
        same_operator = bool(op_a and op_b and op_a["operation_name"] == op_b["operation_name"])
        same_args = bool(same_operator and op_a["op_fingerprint"] == op_b["op_fingerprint"])
        out_a = op_a["output_rows"] if op_a else None
        out_b = op_b["output_rows"] if op_b else None
        dur_a = op_a["duration_seconds"] if op_a else None
        dur_b = op_b["duration_seconds"] if op_b else None
        rows.append(
            {
                "operation_idx": idx,
                "operation_name_a": op_a["operation_name"] if op_a else None,
                "operation_name_b": op_b["operation_name"] if op_b else None,
                "same_operator": same_operator,
                "same_args": same_args,
                "input_rows_a": op_a["input_rows"] if op_a else None,
                "input_rows_b": op_b["input_rows"] if op_b else None,
                "output_rows_a": out_a,
                "output_rows_b": out_b,
                "output_rows_delta": (out_b - out_a) if (out_a is not None and out_b is not None) else None,
                "duration_seconds_a": dur_a,
                "duration_seconds_b": dur_b,
                "duration_delta_seconds": (dur_b - dur_a) if (dur_a is not None and dur_b is not None) else None,
                "status_a": op_a["status"] if op_a else None,
                "status_b": op_b["status"] if op_b else None,
            }
        )
    return rows


def _canonical_id_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _scan_output(
    files: list[Path],
    work_dir: Path,
    input_dataset_path: str | None,
    *,
    id_key: str | None,
    media_keys: tuple[str, ...],
    hash_media: bool,
) -> dict:
    order_hasher = hashlib.sha256(b"dj-order-v1\n")
    row_hashes: Counter[str] = Counter()
    positional_hashes: list[str] = []
    id_index: dict[str, tuple[int, str, object]] = {}
    missing_id_rows = 0
    duplicate_ids = 0
    row_count = 0
    unique_refs: set[str] = set()
    file_digests: dict[str, str] = {}
    unreadable_media: set[str] = set()
    remote_media: set[str] = set()
    hash_cache: dict[Path, str] = {}
    input_dir = _input_dir_from_dataset_path(input_dataset_path)

    for file_path, row in _iter_output_rows(files):
        raw_bytes = _canonical_row_bytes(row)
        row_hash = hashlib.sha256(raw_bytes).hexdigest()
        order_hasher.update(f"{len(raw_bytes)}:".encode("ascii") + raw_bytes + b"\n")
        row_hashes[row_hash] += 1
        positional_hashes.append(row_hash)

        if id_key is not None:
            if isinstance(row, Mapping) and id_key in row:
                try:
                    canonical_id = _canonical_id_key(row[id_key])
                except (TypeError, ValueError):
                    canonical_id = repr(row[id_key])
                if canonical_id in id_index:
                    duplicate_ids += 1
                else:
                    id_index[canonical_id] = (row_count, row_hash, row[id_key])
            else:
                missing_id_rows += 1

        for ref in _extract_media_refs(row, media_keys):
            unique_refs.add(ref)
            if not hash_media or ref in file_digests or ref in unreadable_media or ref in remote_media:
                continue
            if _is_remote_uri(ref):
                remote_media.add(ref)
                continue
            media_path = _resolve_media_path(ref, output_file=file_path, work_dir=work_dir, input_dir=input_dir)
            if media_path is None:
                unreadable_media.add(ref)
                continue
            try:
                file_digests[ref] = _hash_local_file(media_path, hash_cache)
            except OSError:
                unreadable_media.add(ref)

        row_count += 1

    multiset_hasher = hashlib.sha256(b"dj-multiset-v1\n")
    for digest, count in sorted(row_hashes.items()):
        multiset_hasher.update(f"{digest}:{count}\n".encode("ascii"))

    return {
        "row_count": row_count,
        "order_sensitive_sha256": order_hasher.hexdigest(),
        "multiset_sha256": multiset_hasher.hexdigest(),
        "row_hashes": row_hashes,
        "positional_hashes": positional_hashes,
        "id_index": id_index,
        "missing_id_rows": missing_id_rows,
        "duplicate_ids": duplicate_ids,
        "unique_refs": unique_refs,
        "file_digests": file_digests,
        "unreadable_media": sorted(unreadable_media),
        "remote_media": _redacted_media_refs(remote_media),
    }


def _collect_rows_for_ids(files: list[Path], id_key: str, target_ids: set[str]) -> dict[str, object]:
    found: dict[str, object] = {}
    for _, row in _iter_output_rows(files):
        if len(found) == len(target_ids):
            break
        if isinstance(row, Mapping) and id_key in row:
            try:
                canonical_id = _canonical_id_key(row[id_key])
            except (TypeError, ValueError):
                canonical_id = repr(row[id_key])
            if canonical_id in target_ids and canonical_id not in found:
                found[canonical_id] = row
    return found


def _compute_output_diff(
    work_dir_a: Path,
    work_dir_b: Path,
    manifest_a: dict,
    manifest_b: dict,
    *,
    id_key: str | None,
    compare_outputs: bool,
    media_keys: tuple[str, ...],
    hash_media: bool,
    max_sample_diffs: int,
) -> dict:
    if not compare_outputs:
        return {"compared": False, "reason": "outputs_not_compared"}

    status_a, files_a, reason_a = _resolve_output_files(
        work_dir_a, manifest_a["output"]["output_path"], manifest_a["output"]["artifacts"]
    )
    status_b, files_b, reason_b = _resolve_output_files(
        work_dir_b, manifest_b["output"]["output_path"], manifest_b["output"]["artifacts"]
    )
    if status_a != "ok" or status_b != "ok":
        return {
            "compared": False,
            "reason": reason_a or reason_b,
            "status_a": status_a,
            "status_b": status_b,
            "files_a": [str(f) for f in files_a],
            "files_b": [str(f) for f in files_b],
        }

    try:
        scan_a = _scan_output(
            files_a,
            work_dir_a,
            manifest_a["input"]["dataset_path"],
            id_key=id_key,
            media_keys=media_keys,
            hash_media=hash_media,
        )
        scan_b = _scan_output(
            files_b,
            work_dir_b,
            manifest_b["input"]["dataset_path"],
            id_key=id_key,
            media_keys=media_keys,
            hash_media=hash_media,
        )
    except (OSError, ValueError, UnicodeDecodeError):
        return {
            "compared": False,
            "reason": "output_unreadable",
            "status_a": status_a,
            "status_b": status_b,
            "files_a": [str(f) for f in files_a],
            "files_b": [str(f) for f in files_b],
        }

    order_equal = scan_a["order_sensitive_sha256"] == scan_b["order_sensitive_sha256"]
    multiset_equal = scan_a["multiset_sha256"] == scan_b["multiset_sha256"]
    row_count_a = scan_a["row_count"]
    row_count_b = scan_b["row_count"]

    refs_a: set[str] = scan_a["unique_refs"]
    refs_b: set[str] = scan_b["unique_refs"]
    has_external_media = bool(refs_a or refs_b)
    modified_media_files: list[dict] = []
    if hash_media:
        digests_a = scan_a["file_digests"]
        digests_b = scan_b["file_digests"]
        for ref in sorted(set(digests_a) & set(digests_b)):
            if digests_a[ref] != digests_b[ref]:
                modified_media_files.append({"path": ref, "sha256_a": digests_a[ref], "sha256_b": digests_b[ref]})

    media_summary = {
        "media_keys": list(media_keys),
        "hashed": hash_media,
        "has_external_media": has_external_media,
        "unique_refs_a": len(refs_a),
        "unique_refs_b": len(refs_b),
        "only_in_a": _redacted_media_refs(refs_a - refs_b),
        "only_in_b": _redacted_media_refs(refs_b - refs_a),
        "modified_media_count": len(modified_media_files),
        "modified_media_files": modified_media_files,
        "unreadable_a": scan_a["unreadable_media"],
        "unreadable_b": scan_b["unreadable_media"],
        "remote_a": scan_a["remote_media"],
        "remote_b": scan_b["remote_media"],
        "equal": (
            not has_external_media
            if not hash_media
            else (
                refs_a == refs_b
                and not modified_media_files
                and not scan_a["unreadable_media"]
                and not scan_b["unreadable_media"]
                and not scan_a["remote_media"]
                and not scan_b["remote_media"]
            )
        ),
    }

    output_diff: dict = {
        "compared": True,
        "files_a": [str(f) for f in files_a],
        "files_b": [str(f) for f in files_b],
        "row_count_a": row_count_a,
        "row_count_b": row_count_b,
        "order_sensitive_sha256_a": scan_a["order_sensitive_sha256"],
        "order_sensitive_sha256_b": scan_b["order_sensitive_sha256"],
        "multiset_sha256_a": scan_a["multiset_sha256"],
        "multiset_sha256_b": scan_b["multiset_sha256"],
        "order_equal": order_equal,
        "multiset_equal": multiset_equal,
        "modified_media_files": modified_media_files,
        "media": media_summary,
    }

    if id_key is None:
        shared_counter = scan_a["row_hashes"] & scan_b["row_hashes"]
        shared_rows = sum(shared_counter.values())
        positional_changes = (
            sum(1 for ha, hb in zip(scan_a["positional_hashes"], scan_b["positional_hashes"]) if ha != hb)
            if row_count_a == row_count_b
            else None
        )
        output_diff.update(
            {
                "mode": "row_hash",
                "shared_rows": shared_rows,
                "only_in_a": row_count_a - shared_rows,
                "only_in_b": row_count_b - shared_rows,
                "positional_changes": positional_changes,
            }
        )
    else:
        index_a = scan_a["id_index"]
        index_b = scan_b["id_index"]
        keys_a = set(index_a)
        keys_b = set(index_b)
        shared_keys = keys_a & keys_b
        only_a_keys = sorted(keys_a - keys_b, key=lambda k: index_a[k][0])
        only_b_keys = sorted(keys_b - keys_a, key=lambda k: index_b[k][0])
        order_a = sorted(shared_keys, key=lambda k: index_a[k][0])
        order_b = sorted(shared_keys, key=lambda k: index_b[k][0])
        modified_keys = [k for k in order_a if index_a[k][1] != index_b[k][1]]
        reordered_shared_ids = sum(1 for ka, kb in zip(order_a, order_b) if ka != kb)

        sample_diffs: list[dict] = []
        if modified_keys and max_sample_diffs > 0:
            selected_keys = modified_keys[:max_sample_diffs]
            target_set = set(selected_keys)
            try:
                rows_a = _collect_rows_for_ids(files_a, id_key, target_set)
                rows_b = _collect_rows_for_ids(files_b, id_key, target_set)
            except (OSError, ValueError, UnicodeDecodeError):
                rows_a, rows_b = {}, {}
            for key in selected_keys:
                row_a = rows_a.get(key)
                row_b = rows_b.get(key)
                if isinstance(row_a, Mapping) and isinstance(row_b, Mapping):
                    fields_a = set(row_a)
                    fields_b = set(row_b)
                    changed_fields = sorted(
                        field
                        for field in fields_a & fields_b
                        if _canonical_row_bytes(row_a[field]) != _canonical_row_bytes(row_b[field])
                    )
                    added_fields = sorted(fields_b - fields_a)
                    removed_fields = sorted(fields_a - fields_b)
                else:
                    changed_fields = ["<row>"]
                    added_fields = []
                    removed_fields = []
                sample_diffs.append(
                    {
                        "id": index_a[key][2],
                        "changed_fields": changed_fields,
                        "added_fields_in_b": added_fields,
                        "removed_fields_in_b": removed_fields,
                        "row_index_a": index_a[key][0],
                        "row_index_b": index_b[key][0],
                    }
                )

        output_diff.update(
            {
                "mode": "id_key",
                "id_key": id_key,
                "shared_ids": len(shared_keys),
                "only_in_a": len(only_a_keys),
                "only_in_b": len(only_b_keys),
                "only_in_a_sample": [index_a[k][2] for k in only_a_keys[:max_sample_diffs]],
                "only_in_b_sample": [index_b[k][2] for k in only_b_keys[:max_sample_diffs]],
                "modified_shared_ids": len(modified_keys),
                "reordered_shared_ids": reordered_shared_ids,
                "missing_id_rows_a": scan_a["missing_id_rows"],
                "missing_id_rows_b": scan_b["missing_id_rows"],
                "duplicate_ids_a": scan_a["duplicate_ids"],
                "duplicate_ids_b": scan_b["duplicate_ids"],
                "sample_diffs": sample_diffs,
            }
        )
    return output_diff


def _find_limitations(manifest_a: dict, manifest_b: dict) -> list[str]:
    limitations: list[str] = []
    for job_manifest in (manifest_a, manifest_b):
        ops = job_manifest["operators"]
        if len(ops) >= 2 and any(op["output_rows"] is None for op in ops[:-1]):
            limitations.append("ray_intermediate_row_counts_unavailable")
            break
    return limitations


def _compute_earliest_divergence(
    manifest_a: dict,
    manifest_b: dict,
    recipe_diff: dict,
    operator_diff: list[dict],
    difference_kinds: list[str],
    limitations: list[str],
) -> dict:
    ops_a = _effective_ops(manifest_a)
    ops_b = _effective_ops(manifest_b)
    config_idx: int | None = None
    config_detail: dict | None = None

    for idx in range(max(len(ops_a), len(ops_b))):
        op_a = ops_a[idx] if idx < len(ops_a) else None
        op_b = ops_b[idx] if idx < len(ops_b) else None
        if op_a is None or op_b is None:
            config_idx = idx
            config_detail = {
                "operation_idx": idx,
                "operation_name_a": op_a["operation_name"] if op_a else None,
                "operation_name_b": op_b["operation_name"] if op_b else None,
                "reason": "added_in_b" if op_a is None else "removed_in_b",
            }
            break
        if op_a["operation_name"] != op_b["operation_name"]:
            config_idx = idx
            config_detail = {
                "operation_idx": idx,
                "operation_name_a": op_a["operation_name"],
                "operation_name_b": op_b["operation_name"],
                "reason": "operator_changed",
            }
            break
        if op_a["op_fingerprint"] != op_b["op_fingerprint"]:
            config_idx = idx
            config_detail = {
                "operation_idx": idx,
                "operation_name_a": op_a["operation_name"],
                "operation_name_b": op_b["operation_name"],
                "reason": "args_changed",
            }
            break

    if config_idx is None and recipe_diff["config_diffs"]:
        config_detail = {"reason": "top_level_config_changed", "keys": sorted(recipe_diff["config_diffs"])}

    observed_data: int | str | None = None
    observed_detail: dict | None = None
    for step in operator_diff:
        out_a = step["output_rows_a"]
        out_b = step["output_rows_b"]
        if out_a is not None and out_b is not None and out_a != out_b:
            observed_data = step["operation_idx"]
            observed_detail = {
                "operation_idx": step["operation_idx"],
                "output_rows_a": out_a,
                "output_rows_b": out_b,
                "delta": out_b - out_a,
            }
            break

    if observed_data is None and any(
        kind in difference_kinds for kind in ("output_row_count", "output_content", "output_row_order", "media_content")
    ):
        observed_data = "final_output"
        observed_detail = {
            "kinds": [
                kind
                for kind in ("output_row_count", "output_content", "output_row_order", "media_content")
                if kind in difference_kinds
            ]
        }

    return {
        "config": config_idx,
        "config_detail": config_detail,
        "observed_data": observed_data,
        "observed_data_detail": observed_detail,
        "limitations": limitations,
    }


def compare(
    work_dir_a: str | Path,
    work_dir_b: str | Path,
    *,
    id_key: str | None = None,
    compare_outputs: bool = True,
    media_keys: list[str] | tuple[str, ...] | None = None,
    hash_media: bool = False,
    max_sample_diffs: int = 20,
) -> dict[str, object]:
    """Compare two DJ job directories across recipes, operator telemetry, outputs, and optional media bytes."""
    if not 0 <= max_sample_diffs <= 1000:
        raise ValueError("max_sample_diffs must be between 0 and 1000")
    resolved_media_keys = DEFAULT_MEDIA_KEYS if media_keys is None else tuple(str(k) for k in media_keys)
    path_a = Path(work_dir_a)
    path_b = Path(work_dir_b)

    manifest_a = manifest(path_a, hash_outputs=False, hash_media=False, media_keys=resolved_media_keys)
    manifest_b = manifest(path_b, hash_outputs=False, hash_media=False, media_keys=resolved_media_keys)

    recipe_diff = _compute_recipe_diff(manifest_a, manifest_b)
    operator_diff = _compute_operator_diff(manifest_a, manifest_b)
    output_diff = _compute_output_diff(
        path_a,
        path_b,
        manifest_a,
        manifest_b,
        id_key=id_key,
        compare_outputs=compare_outputs,
        media_keys=resolved_media_keys,
        hash_media=hash_media,
        max_sample_diffs=max_sample_diffs,
    )
    limitations = _find_limitations(manifest_a, manifest_b)

    difference_kinds: list[str] = []
    if not recipe_diff["equal"]:
        difference_kinds.append("recipe")
    if any(
        step["output_rows_a"] is not None
        and step["output_rows_b"] is not None
        and step["output_rows_a"] != step["output_rows_b"]
        for step in operator_diff
    ):
        difference_kinds.append("operator_row_counts")

    unverified_reasons: list[str] = []
    if output_diff["compared"]:
        media = output_diff["media"]
        if output_diff["row_count_a"] != output_diff["row_count_b"]:
            difference_kinds.append("output_row_count")
        if not output_diff["multiset_equal"]:
            difference_kinds.append("output_content")
        elif not output_diff["order_equal"]:
            difference_kinds.append("output_row_order")
        if hash_media and output_diff["modified_media_files"]:
            difference_kinds.append("media_content")

        if not output_diff["order_equal"] or (hash_media and output_diff["modified_media_files"]):
            verdict = "verified_different"
        elif media["has_external_media"] and not hash_media:
            verdict = "unverified"
            unverified_reasons.append("external_media_not_hashed")
        elif hash_media and (media["remote_a"] or media["remote_b"] or media["unreadable_a"] or media["unreadable_b"]):
            verdict = "unverified"
            if media["remote_a"] or media["remote_b"]:
                unverified_reasons.append("remote_media_unreadable")
            if media["unreadable_a"] or media["unreadable_b"]:
                unverified_reasons.append("external_media_unreadable")
        else:
            verdict = "verified_equal"
    else:
        final_rows_a = manifest_a["output"]["output_rows"]
        final_rows_b = manifest_b["output"]["output_rows"]
        if final_rows_a is not None and final_rows_b is not None and final_rows_a != final_rows_b:
            difference_kinds.append("output_row_count")
        if "output_row_count" in difference_kinds or "operator_row_counts" in difference_kinds:
            verdict = "verified_different"
        else:
            verdict = "unverified"
            unverified_reasons = _dedupe([str(output_diff["reason"])] + limitations)

    difference_kinds = _dedupe(difference_kinds)
    earliest_divergence = _compute_earliest_divergence(
        manifest_a, manifest_b, recipe_diff, operator_diff, difference_kinds, limitations
    )

    return {
        "schema_version": 1,
        "verdict": verdict,
        "unverified_reasons": unverified_reasons,
        "difference_kinds": difference_kinds,
        "job_a": {"work_dir": str(path_a), "job_id": manifest_a["job_id"], "status": manifest_a["status"]},
        "job_b": {"work_dir": str(path_b), "job_id": manifest_b["job_id"], "status": manifest_b["status"]},
        "recipe_diff": recipe_diff,
        "operator_diff": operator_diff,
        "earliest_divergence": earliest_divergence,
        "output_diff": output_diff,
    }
