import os
from functools import wraps
from typing import Optional

import pyarrow as pa
from pydantic import PositiveInt

from ..base_op import OPERATORS, Deduplicator
from ._audio_overlap_fingerprint import (
    DiskAudioOverlapIndex,
    FingerprintConfig,
    deserialize_fingerprint,
    extract_audio_fingerprint,
    resolve_overlaps_and_audit,
    serialize_fingerprint,
)

OP_NAME = "audio_overlap_deduplicator"
_TEMP_FP_COL = "__dj_audio_overlap_fp__"


def _audit_column(records, id_type):
    # Preserve the match schema even when every list is empty.
    match = pa.struct(
        {
            "source_doc_idx": pa.int64(),
            "source_doc_id": id_type,
            "source_audio_idx": pa.int64(),
            "target_audio_idx": pa.int64(),
            "source_start_sec": pa.float64(),
            "source_end_sec": pa.float64(),
            "target_start_sec": pa.float64(),
            "target_end_sec": pa.float64(),
            "offset_sec": pa.float64(),
            "overlap_duration_sec": pa.float64(),
            "target_coverage": pa.float64(),
            "matched_landmarks": pa.int64(),
            "spectral_correlation": pa.float64(),
        }
    )
    counts = pa.struct(
        {
            key: pa.int64()
            for key in (
                "silence_frames",
                "repetitive_landmarks",
                "ubiquitous_landmarks",
                "candidate_truncations",
            )
        }
    )
    schema = pa.struct(
        {
            "audio_count": pa.int64(),
            "matches": pa.list_(match),
            "removed_eligible": pa.bool_(),
            "suppressed_counts": counts,
        }
    )
    return pa.array(records, type=schema)


@OPERATORS.register_module(OP_NAME)
class AudioOverlapDeduplicator(Deduplicator):
    """Detects time-shifted audio excerpts across samples and audits their aligned spans.

    Uses a disk-backed spectral landmark index on CPU. In remove mode only a
    single-audio row covered by an earlier retained source can be dropped.
    """

    _supported_exec_modes = ("default",)
    _inline_single_cpu_hash = True

    def __init__(
        self,
        action: str = "audit",
        audit_field: Optional[str] = "audio_overlap_audit",
        source_id_key: Optional[str] = None,
        sample_rate: PositiveInt = 8000,
        n_fft: PositiveInt = 512,
        hop_length: PositiveInt = 256,
        min_overlap_seconds: float = 10.0,
        min_full_coverage_ratio: float = 0.95,
        silence_rms_threshold: float = 1e-3,
        max_landmark_df: Optional[PositiveInt] = None,
        max_landmark_df_ratio: float = 0.10,
        min_matched_landmarks: PositiveInt = 10,
        max_gap_seconds: float = 3.0,
        offset_tolerance_frames: PositiveInt = 2,
        min_spectral_correlation: float = 0.50,
        max_candidates_per_target: PositiveInt = 32,
        num_index_partitions: PositiveInt = 16,
        temp_dir: Optional[str] = None,
        *args,
        **kwargs,
    ):
        """
        :param action: 'audit' keeps every row. 'remove' drops covered single-audio rows.
        :param audit_field: Output column, or None to disable annotations.
        :param source_id_key: Optional original row identifier column.
        :param sample_rate: Mono analysis rate in Hz.
        :param n_fft: Hann window size in samples.
        :param hop_length: Samples between adjacent frames.
        :param min_overlap_seconds: Minimum continuous verified duration.
        :param min_full_coverage_ratio: Fraction of the target required for removal.
        :param silence_rms_threshold: Absolute RMS floor for active frames.
        :param max_landmark_df: Optional absolute track frequency cap.
        :param max_landmark_df_ratio: Fractional frequency cap with a floor of 20 tracks.
        :param min_matched_landmarks: Minimum distinct aligned anchor pairs.
        :param max_gap_seconds: Maximum gap between successive matched anchors.
        :param offset_tolerance_frames: Allowed jitter in the relative offset.
        :param min_spectral_correlation: Minimum mean temporal band correlation.
        :param max_candidates_per_target: Maximum earlier tracks verified per target.
        :param num_index_partitions: Number of on-disk posting and vote partitions.
        :param temp_dir: Existing parent directory for private scratch space.
        """
        super().__init__(*args, **kwargs)
        if action not in ("audit", "remove"):
            raise ValueError("action must be 'audit' or 'remove'")
        for name, key in (
            ("audit_field", audit_field),
            ("source_id_key", source_id_key),
        ):
            if key is not None and (not isinstance(key, str) or not key.strip() or key == _TEMP_FP_COL):
                raise ValueError(f"{name} must be a nonempty, nonreserved column name or None")
        if audit_field is not None and audit_field in (self.audio_key, source_id_key):
            raise ValueError("audit_field must differ from the audio and source ID columns")
        if temp_dir is not None and (not isinstance(temp_dir, (str, os.PathLike)) or not os.path.isdir(temp_dir)):
            raise ValueError("temp_dir must be an existing directory")
        self.action, self.audit_field, self.source_id_key = (
            action,
            audit_field,
            source_id_key,
        )
        self.temp_dir = temp_dir
        self.cfg = FingerprintConfig(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            min_overlap_seconds=min_overlap_seconds,
            min_full_coverage_ratio=min_full_coverage_ratio,
            silence_rms_threshold=silence_rms_threshold,
            max_landmark_df=max_landmark_df,
            max_landmark_df_ratio=max_landmark_df_ratio,
            min_matched_landmarks=min_matched_landmarks,
            max_gap_seconds=max_gap_seconds,
            offset_tolerance_frames=offset_tolerance_frames,
            min_spectral_correlation=min_spectral_correlation,
            max_candidates_per_target=max_candidates_per_target,
            num_index_partitions=num_index_partitions,
        )
        self.cfg.validate()
        self.last_run_stats = {}
        mapped = self.compute_hash

        @wraps(mapped)
        def dispatch(sample, *args, **kwargs):
            # An audio-only row has a flat list of slots. The generic map
            # wrapper interprets any set of equal-length lists as a batch.
            if isinstance(sample, dict):
                slots = sample.get(self.audio_key)
                if not sample or (
                    isinstance(slots, list) and (not slots or isinstance(slots[0], (str, os.PathLike, dict)))
                ):
                    return self._compute_hash(sample.copy(), *args, **kwargs)
            result = mapped(sample, *args, **kwargs)
            if result.get(_TEMP_FP_COL) == [[]]:
                # An empty first batch otherwise fixes Arrow's column type to list<null>.
                result[_TEMP_FP_COL] = [pa.scalar([], type=pa.list_(pa.binary()))]
            return result

        self.compute_hash = dispatch

    def run(self, dataset, *, exporter=None, tracer=None, reduce=True):
        if any(cls.__name__ == "RayDataset" for cls in type(dataset).__mro__):
            raise NotImplementedError("audio_overlap_deduplicator requires the standalone executor")
        return super().run(dataset, exporter=exporter, tracer=tracer, reduce=reduce)

    def compute_hash(self, sample, context=False):
        sample[_TEMP_FP_COL] = [
            serialize_fingerprint(extract_audio_fingerprint(audio, self.cfg))
            for audio in sample.get(self.audio_key) or []
        ]
        return sample

    def process(self, dataset, show_num=0):
        self.last_run_stats = {}
        mapped = _TEMP_FP_COL in dataset.column_names
        counts = []
        source_ids = None
        id_type = pa.string()
        if self.source_id_key:
            if self.source_id_key not in dataset.column_names:
                raise ValueError(f"Missing source ID column {self.source_id_key!r}")
            source_ids = dataset[self.source_id_key][:]
            id_type = dataset.data.schema.field(self.source_id_key).type
        try:
            with DiskAudioOverlapIndex(self.cfg, self.temp_dir) as index:
                rows = dataset.select_columns([_TEMP_FP_COL]) if mapped else dataset
                for doc, row in enumerate(rows):
                    items = row.get(_TEMP_FP_COL if mapped else self.audio_key) or []
                    counts.append(len(items))
                    for idx, item in enumerate(items):
                        fp = deserialize_fingerprint(item) if mapped else extract_audio_fingerprint(item, self.cfg)
                        index.add_track(doc, idx, fp)
                overlaps = index.find_overlaps()
                keep, audit, removed = resolve_overlaps_and_audit(
                    counts,
                    index.track_docs,
                    index.track_audios,
                    overlaps,
                    self.action,
                    self.cfg.min_full_coverage_ratio,
                    source_ids,
                    silence=index.silence,
                    repetitive=index.repetitive,
                    ubiquitous=index.suppressed_ubiquitous_by_track,
                    truncations=index.candidate_truncations_by_track,
                )
                self.last_run_stats = dict(
                    index.statistics(),
                    verified_overlaps=len(overlaps),
                    removed_rows=len(removed),
                )
        finally:
            if mapped:
                dataset = dataset.remove_columns([_TEMP_FP_COL])

        pairs = {}
        if show_num > 0:
            for target, record in enumerate(audit):
                for match in record["matches"]:
                    source = match["source_doc_idx"]
                    if self.action == "remove" and removed.get(target) != source:
                        continue
                    pairs[f"{source}-{target}"] = [dataset[source], dataset[target]]
                    if len(pairs) == show_num:
                        break
                if len(pairs) == show_num:
                    break
        if self.action == "remove":
            dataset = dataset.select([i for i, retain in enumerate(keep) if retain])
        if self.audit_field is not None:
            if self.audit_field in dataset.column_names:
                dataset = dataset.remove_columns([self.audit_field])
            records = [record for record, retain in zip(audit, keep) if retain]
            dataset = dataset.add_column(self.audit_field, _audit_column(records, id_type))
        return dataset, pairs
