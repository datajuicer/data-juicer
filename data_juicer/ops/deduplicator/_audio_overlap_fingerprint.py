"""CPU audio constellation fingerprints, offset voting and overlap verification.

Only the disk index owns I/O state. Partition and candidate functions also work
on independent arrays, without a dataset, registry or execution framework.
"""

import math
import os
import shutil
import struct
import tempfile
import wave
from array import array
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

POSTING_DTYPE = np.dtype([("landmark", "<u8"), ("track_id", "<u4"), ("frame", "<u4")], align=False)
TRACK_LANDMARK_DTYPE = np.dtype([("landmark", "<u8"), ("frame", "<u4"), ("target_frame", "<u4")], align=False)
VOTE_DTYPE = np.dtype([("src_track", "<u4"), ("dst_track", "<u4"), ("offset_bin", "<i4")], align=False)
_FRAME_CHUNK = 4096
_BUFFER_SIZE = 131072


@dataclass(frozen=True)
class FingerprintConfig:
    sample_rate: int = 8000
    n_fft: int = 512
    hop_length: int = 256
    min_freq_hz: float = 300.0
    max_freq_hz: float = 3500.0
    silence_rms_threshold: float = 1e-3
    relative_silence_ratio: float = 0.03
    peak_time_neighborhood: int = 4
    peak_freq_neighborhood: int = 6
    peak_prominence_db: float = 6.0
    max_peaks_per_frame: int = 5
    target_min_frames: int = 2
    target_max_frames: int = 64
    target_max_freq_delta: int = 64
    fan_out: int = 5
    max_landmark_per_track: int = 8
    num_subbands: int = 8
    offset_tolerance_frames: int = 2
    min_matched_landmarks: int = 10
    min_overlap_seconds: float = 10.0
    max_gap_seconds: float = 3.0
    min_spectral_correlation: float = 0.50
    min_full_coverage_ratio: float = 0.95
    max_landmark_df: Optional[int] = None
    max_landmark_df_ratio: float = 0.10
    min_ubiquitous_df: int = 20
    max_candidates_per_target: int = 32
    num_index_partitions: int = 16

    @property
    def frequency_bins(self):
        scale = self.n_fft / self.sample_rate
        return (
            math.ceil(self.min_freq_hz * scale),
            math.floor(self.max_freq_hz * scale) + 1,
        )

    def validate(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "max_landmark_df" and value is None:
                continue
            if field.type in (int, Optional[int]):
                if type(value) is not int or value < 1:
                    raise ValueError(f"{field.name} must be a positive integer")
            elif type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} must be finite and nonnegative")
        if self.n_fft > 8192 or self.hop_length > self.n_fft:
            raise ValueError("Require hop_length <= n_fft <= 8192")
        if not self.min_freq_hz < self.max_freq_hz <= self.sample_rate / 2:
            raise ValueError("Require min_freq_hz < max_freq_hz <= sample_rate / 2")
        lo, hi = self.frequency_bins
        if not 2 <= self.num_subbands <= hi - lo <= 4096:
            raise ValueError("Require at least two subbands and one frequency bin per band (at most 4096 bins)")
        if not self.target_min_frames <= self.target_max_frames < 4096:
            raise ValueError("Require target_min_frames <= target_max_frames < 4096")
        if self.min_overlap_seconds <= 0 or self.max_gap_seconds <= 0:
            raise ValueError("min_overlap_seconds and max_gap_seconds must be positive")
        if not 0 < self.min_full_coverage_ratio <= 1 or not 0 < self.max_landmark_df_ratio <= 1:
            raise ValueError("min_full_coverage_ratio and max_landmark_df_ratio must be in (0, 1]")
        if (
            max(
                self.relative_silence_ratio,
                self.silence_rms_threshold,
                self.min_spectral_correlation,
            )
            > 1
        ):
            raise ValueError("Silence thresholds and min_spectral_correlation must be in [0, 1]")
        if self.num_index_partitions >= 2**32:
            raise ValueError("num_index_partitions exceeds the shard key range")

    def effective_max_df(self, num_tracks):
        return self.max_landmark_df or max(self.min_ubiquitous_df, math.ceil(self.max_landmark_df_ratio * num_tracks))


@dataclass
class AudioFingerprint:
    duration_sec: float
    num_frames: int
    suppressed_silence_frames: int
    suppressed_repetitive_landmarks: int
    landmarks: np.ndarray
    subband_env: np.ndarray
    active_mask: np.ndarray


def _read_pcm(path):
    with wave.open(path, "rb") as stream:
        width = stream.getsampwidth()
        raw = stream.readframes(stream.getnframes())
        if width == 1:
            values = np.frombuffer(raw, "u1").astype(np.float32) - 128
        elif width == 3:
            # Put the sign byte in the high byte of a signed 32-bit word.
            packed = np.zeros((len(raw) // 3, 4), dtype="u1")
            packed[:, 1:] = np.frombuffer(raw, "u1").reshape(-1, 3)
            values = packed.view("<i4").ravel() >> 8
        elif width in (2, 4):
            values = np.frombuffer(raw, f"<i{width}")
        else:
            raise wave.Error("Unsupported PCM width")
        pcm = values.astype(np.float32) / float(1 << (width * 8 - 1))
        return (
            pcm.reshape(-1, stream.getnchannels()).mean(axis=1),
            stream.getframerate(),
        )


def _decode_path(path):
    with open(path, "rb") as stream:
        header = stream.read(12)
    if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        try:
            return _read_pcm(path)
        except (wave.Error, EOFError):
            pass
    from data_juicer.utils.mm_utils import load_audio

    try:
        return load_audio(path, sampling_rate=None)
    except Exception as exc:
        raise RuntimeError(f"Cannot decode {path!r}. Check the file and optional audio codec dependencies.") from exc


def load_audio_mono(audio_input: Any, target_sr: int) -> Tuple[np.ndarray, float]:
    """Load local PCM, an optional codec supported by datasets, or a decoded audio dictionary."""
    if isinstance(audio_input, dict) and audio_input.get("array") is not None:
        samples, rate = audio_input["array"], audio_input.get("sampling_rate")
    else:
        path = audio_input.get("path") if isinstance(audio_input, dict) else audio_input
        if not isinstance(path, (str, os.PathLike)):
            raise ValueError("Expected a local path or an audio dictionary containing array and sampling_rate")
        samples, rate = _decode_path(os.fsdecode(path))
    if not isinstance(rate, (int, np.integer)) or rate <= 0:
        raise ValueError("sampling_rate must be a positive integer")
    mono = np.asarray(samples, dtype=np.float32)
    if mono.ndim == 2:
        # Accept both channels-first and channels-last audio arrays.
        channel_axis = 0 if mono.shape[0] <= mono.shape[1] else 1
        mono = mono.mean(axis=channel_axis) if mono.size else np.empty(0, np.float32)
    if mono.ndim != 1:
        raise ValueError("Expected a one- or two-dimensional audio array")
    mono = np.nan_to_num(mono, posinf=0.0, neginf=0.0)
    return resample_mono_audio(mono, rate, target_sr), len(mono) / float(rate)


def resample_mono_audio(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Interpolate on the target clock, low-pass filtering before decimation."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Sampling rates must be positive")
    x = np.ascontiguousarray(waveform, dtype=np.float32)
    if orig_sr == target_sr or not x.size:
        return x
    block = 1_000_000
    if orig_sr > target_sr:
        radius = min(16, max(4, math.ceil(2 * orig_sr / target_sr)))
        cutoff = 0.45 * target_sr / orig_sr
        kernel = np.sinc(2 * cutoff * np.arange(-radius, radius + 1)) * np.hanning(2 * radius + 1)
        kernel = (kernel / kernel.sum()).astype(np.float32)
        filtered = np.empty_like(x)
        for start in range(0, len(x), block):
            stop = min(len(x), start + block)
            lo = max(0, start - radius)
            part = x[lo : stop + radius]
            if len(part) < len(kernel):
                part = np.pad(part, (0, len(kernel) - len(part)))
            filtered[start:stop] = np.convolve(part, kernel, mode="same")[start - lo : stop - lo]
        x = filtered
    out = np.empty(max(1, round(len(x) * (target_sr / float(orig_sr)))), np.float32)
    for start in range(0, len(out), block):
        stop = min(len(out), start + block)
        coords = np.arange(start, stop) * (orig_sr / target_sr)
        left = np.minimum(coords.astype(np.int64), len(x) - 1)
        out[start:stop] = x[left] + (coords - left) * (x[np.minimum(left + 1, len(x) - 1)] - x[left])
    return out


def _spectral_peaks(db, cfg):
    """Return local maxima in time/frequency order with deterministic tie breaking."""
    f, t = cfg.peak_freq_neighborhood, cfg.peak_time_neighborhood
    # Keep the frequency reduction contiguous over *time* for the sliding maximum.
    padded = np.pad(db.T.copy(), ((f, f), (0, 0)), mode="edge")
    neighbors = sliding_window_view(padded, 2 * f + 1, axis=0)
    prominence = db - neighbors.mean(axis=-1).T
    maxima = np.pad(neighbors.max(axis=-1).T, ((t, t), (0, 0)), mode="edge")
    maxima = sliding_window_view(maxima, 2 * t + 1, axis=0).max(axis=-1)
    time, freq = np.nonzero((db == maxima) & (prominence >= cfg.peak_prominence_db))
    if not len(time):
        return time, freq
    order = np.lexsort((-prominence[time, freq], time))
    starts = np.r_[0, np.flatnonzero(np.diff(time[order])) + 1]
    ranks = np.arange(len(time)) - np.repeat(starts, np.diff(np.r_[starts, len(time)]))
    keep = np.sort(order[ranks < cfg.max_peaks_per_frame])
    return time[keep], freq[keep]


def _landmarks(time, freq, cfg):
    """Pair each anchor with its nearest qualifying future targets in bounded blocks."""
    parts = []
    first = np.searchsorted(time, time + cfg.target_min_frames)
    last = np.searchsorted(time, time + cfg.target_max_frames, side="right")
    for begin in range(0, len(time), _FRAME_CHUNK):
        anchors = np.arange(begin, min(begin + _FRAME_CHUNK, len(time)))
        widths = last[anchors] - first[anchors]
        targets = first[anchors, None] + np.arange(widths.max())
        valid = targets < last[anchors, None]
        targets[~valid] = 0
        valid &= np.abs(freq[targets] - freq[anchors, None]) <= cfg.target_max_freq_delta
        rows, cols = np.nonzero(valid & (valid.cumsum(axis=1) <= cfg.fan_out))
        i, j = anchors[rows], targets[rows, cols]
        part = np.empty(len(i), TRACK_LANDMARK_DTYPE)
        part["landmark"] = (freq[i] << 24) | (freq[j] << 12) | (time[j] - time[i])
        part["frame"], part["target_frame"] = time[i], time[j]
        parts.append(part)
    if not parts:
        return np.empty(0, TRACK_LANDMARK_DTYPE), 0
    records = np.concatenate(parts)
    records = records[np.lexsort((records["frame"], records["landmark"]))]
    _, counts = np.unique(records["landmark"], return_counts=True)
    keep = np.repeat(counts <= cfg.max_landmark_per_track, counts)
    return records[keep], int(np.count_nonzero(~keep))


def extract_fingerprint_from_waveform(
    waveform: np.ndarray, duration_sec: float, cfg: FingerprintConfig
) -> AudioFingerprint:
    cfg.validate()
    n, hop = cfg.n_fft, cfg.hop_length
    # Include the final partial hop, so a track ending on the duration threshold
    # can be verified right up to its actual end.
    count = max(1, 1 + math.ceil((len(waveform) - n) / hop)) if len(waveform) else 0
    env = np.zeros((count, cfg.num_subbands), np.int8)
    if not count:
        return AudioFingerprint(
            duration_sec,
            0,
            0,
            0,
            np.empty(0, TRACK_LANDMARK_DTYPE),
            env,
            np.zeros(0, bool),
        )
    pad = (count - 1) * hop + n - len(waveform)
    frames = sliding_window_view(np.pad(np.asarray(waveform, np.float32), (0, pad)), n)[::hop]
    rms = np.empty(count, dtype=np.float32)
    for start in range(0, count, _FRAME_CHUNK):
        chunk = frames[start : start + _FRAME_CHUNK]
        rms[start : start + len(chunk)] = np.sqrt(np.mean(chunk * chunk, axis=1))
    active = rms >= cfg.silence_rms_threshold
    if active.any():
        active &= rms >= cfg.relative_silence_ratio * np.percentile(rms[active], 95)

    lo, hi = cfg.frequency_bins
    bands = np.linspace(0, hi - lo, cfg.num_subbands + 1, dtype=int)
    window = np.hanning(n).astype(np.float32)
    times, freqs = [], []
    for start in range(0, count, _FRAME_CHUNK):
        stop = min(count, start + _FRAME_CHUNK)
        if not active[start:stop].any():
            continue
        left = max(0, start - cfg.peak_time_neighborhood)
        right = min(count, stop + cfg.peak_time_neighborhood)
        mag = np.abs(np.fft.rfft(frames[left:right] * window, axis=1)[:, lo:hi])
        db = 20 * np.log10(mag + 1e-10)
        energy = np.add.reduceat(db[start - left : stop - left], bands[:-1], axis=1) / np.diff(bands)
        energy -= energy.mean(axis=1, keepdims=True)
        env[start:stop] = np.rint(energy.clip(-32, 32) * 3.5).astype(np.int8)
        db[~active[left:right]] = -200
        t, f = _spectral_peaks(db, cfg)
        t += left
        keep = (t >= start) & (t < stop) & active[t]
        times.append(t[keep])
        freqs.append(f[keep])
    env[~active] = 0
    landmarks, dropped = _landmarks(
        np.concatenate(times) if times else np.empty(0, int),
        np.concatenate(freqs) if freqs else np.empty(0, int),
        cfg,
    )
    return AudioFingerprint(duration_sec, count, int((~active).sum()), dropped, landmarks, env, active)


def extract_audio_fingerprint(audio_input, cfg):
    return extract_fingerprint_from_waveform(*load_audio_mono(audio_input, cfg.sample_rate), cfg)


# Versioned, little-endian header followed by fixed-width landmarks, envelope and mask.
_HEADER = struct.Struct("<4sdIIQII")


def serialize_fingerprint(fp: AudioFingerprint) -> bytes:
    header = _HEADER.pack(
        b"AOF1",
        fp.duration_sec,
        fp.num_frames,
        fp.suppressed_silence_frames,
        fp.suppressed_repetitive_landmarks,
        len(fp.landmarks),
        fp.subband_env.shape[1],
    )
    return b"".join(
        (
            header,
            fp.landmarks.tobytes(),
            fp.subband_env.tobytes(),
            fp.active_mask.tobytes(),
        )
    )


def deserialize_fingerprint(blob: bytes) -> AudioFingerprint:
    if len(blob) < _HEADER.size:
        raise ValueError("Truncated audio fingerprint")
    magic, duration, count, silent, repeated, size, bands = _HEADER.unpack_from(blob)
    start = _HEADER.size + size * TRACK_LANDMARK_DTYPE.itemsize
    if magic != b"AOF1" or bands < 2 or len(blob) != start + count * (bands + 1):
        raise ValueError("Invalid audio fingerprint header or length")
    return AudioFingerprint(
        duration,
        count,
        silent,
        repeated,
        np.frombuffer(blob, TRACK_LANDMARK_DTYPE, size, _HEADER.size),
        np.frombuffer(blob, np.int8, count * bands, start).reshape(count, bands),
        np.frombuffer(blob, bool, count, start + count * bands),
    )


def landmark_shard_id(landmarks: np.ndarray, num_shards: int) -> np.ndarray:
    """SplitMix64 followed by multiply-high range reduction."""
    x = np.asarray(landmarks, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    x ^= x >> 31
    return (((x >> 32) * num_shards) >> 32).astype(np.uint32)


def suppress_ubiquitous(postings, effective_max_df):
    """Return sorted cross-track runs, number of hot keys and their discarded postings by track."""
    order = np.lexsort((postings["frame"], postings["track_id"], postings["landmark"]))
    records = postings[order]
    if len(records) < 2:
        return records[:0], 0, {}
    ids, keys = records["track_id"], records["landmark"]
    new_key = np.r_[True, keys[1:] != keys[:-1]]
    new_track = new_key | np.r_[True, ids[1:] != ids[:-1]]
    starts = np.flatnonzero(new_key)
    df = np.add.reduceat(new_track, starts)
    lengths = np.diff(np.r_[starts, len(keys)])
    hot = df > effective_max_df
    tids, counts = np.unique(ids[np.repeat(hot, lengths)], return_counts=True)
    keep = np.repeat((df >= 2) & ~hot, lengths)
    return records[keep], int(hot.sum()), dict(zip(tids.tolist(), counts.tolist()))


def emit_offset_votes(records, track_doc_idx):
    """Yield bounded blocks of signed offsets from sorted, DF-filtered landmark runs.

    Each posting pairs with all later postings in its run. Prefix sums address
    these triangular lists directly, even if one run exceeds the buffer size.
    """
    if not len(records):
        return
    keys, tids = records["landmark"], records["track_id"]
    ends = np.r_[np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    row_ends = np.repeat(ends, np.diff(np.r_[0, ends]))
    cumulative = np.cumsum(row_ends - np.arange(len(records)) - 1, dtype=np.int64)
    docs = np.asarray(track_doc_idx)
    frames = records["frame"].astype(np.int64)
    for start in range(0, cumulative[-1], _BUFFER_SIZE):
        positions = np.arange(start, min(start + _BUFFER_SIZE, cumulative[-1]))
        i = np.searchsorted(cumulative, positions, side="right")
        j = row_ends[i] - (cumulative[i] - positions)
        a, b = docs[tids[i]], docs[tids[j]]
        valid = a != b
        src, dst = np.where(a < b, i, j)[valid], np.where(a < b, j, i)[valid]
        votes = np.empty(len(src), VOTE_DTYPE)
        votes["src_track"], votes["dst_track"] = tids[src], tids[dst]
        votes["offset_bin"] = frames[dst] - frames[src]
        yield votes


def reduce_top_candidates(votes, cfg):
    """Merge offsets within tolerance and keep the best sources for each complete target bucket."""
    if len(votes) < cfg.min_matched_landmarks:
        return [], {}
    order = np.lexsort((votes["offset_bin"], votes["src_track"], votes["dst_track"]))
    ordered = votes[order]
    src, dst = ordered["src_track"], ordered["dst_track"]
    starts = np.r_[0, np.flatnonzero((src[1:] != src[:-1]) | (dst[1:] != dst[:-1])) + 1]
    counts = np.diff(np.r_[starts, len(ordered)])
    possible = counts >= cfg.min_matched_landmarks
    starts, counts = starts[possible], counts[possible]
    if not len(starts):
        return [], {}

    # Search the right edge of every 2*tolerance window in parallel. The
    # pair prefix keeps adjacent groups disjoint even for negative offsets.
    positions = np.arange(counts.sum())
    groups = np.repeat(np.arange(len(counts)), counts)
    boundaries = np.cumsum(counts)
    first = boundaries - counts
    indices = positions + (starts - first)[groups]
    delta = ordered["offset_bin"][indices].astype(np.int64)
    keys = (groups << 32) + delta
    tol = cfg.offset_tolerance_frames
    right = np.minimum(boundaries[groups], np.searchsorted(keys, keys + 2 * tol, side="right"))
    sizes = right - positions
    peak = np.maximum.reduceat(sizes, first)
    winners = np.flatnonzero(peak >= cfg.min_matched_landmarks)
    best = np.minimum.reduceat(np.where(sizes == peak[groups], positions, len(sizes)), first)[winners]
    score = peak[winners]
    # Prefer the median, clamped so both endpoints still fit in the window.
    offset = np.clip(delta[best + score // 2], delta[best + score - 1] - tol, delta[best] + tol)
    sources, targets = src[starts[winners]], dst[starts[winners]]
    rank = np.lexsort((sources, -score, targets))
    candidates, truncations = [], {}
    last, kept = None, 0
    for idx in rank:
        target = int(targets[idx])
        if target != last:
            last, kept = target, 0
        if kept < cfg.max_candidates_per_target:
            candidates.append((int(sources[idx]), target, int(offset[idx])))
            kept += 1
        else:
            truncations[target] = truncations.get(target, 0) + 1
    return candidates, truncations


@dataclass(frozen=True)
class VerifiedOverlap:
    source_start_sec: float
    source_end_sec: float
    target_start_sec: float
    target_end_sec: float
    offset_sec: float
    overlap_duration_sec: float
    target_coverage: float
    matched_landmarks: int
    spectral_correlation: float


def _aligned_cluster(src, dst, approx_delta, cfg):
    """Join sorted keys, collapse common anchor pairs, then find the longest supported region."""
    left = np.searchsorted(src["landmark"], dst["landmark"])
    sizes = np.searchsorted(src["landmark"], dst["landmark"], side="right") - left
    j = np.repeat(np.arange(len(dst)), sizes)
    i = np.arange(len(j)) + (left - (np.cumsum(sizes) - sizes))[j]
    delta = dst["frame"][j].astype(np.int64) - src["frame"][i]
    valid = np.abs(delta - approx_delta) <= cfg.offset_tolerance_frames
    j, delta = j[valid], delta[valid]
    if len(j) < cfg.min_matched_landmarks:
        return None

    # For several keys at one anchor pair, retain the furthest supported t2.
    order = np.lexsort((dst["target_frame"][j], delta, dst["frame"][j]))
    j, delta = j[order], delta[order]
    t1 = dst["frame"][j]
    unique = np.r_[(t1[:-1] != t1[1:]) | (delta[:-1] != delta[1:]), True]
    if unique.sum() < cfg.min_matched_landmarks:
        return None
    exact = float(np.median(delta[unique]))
    aligned = unique & (np.abs(delta - exact) <= cfg.offset_tolerance_frames + 0.5)
    t1, t2 = t1[aligned], dst["target_frame"][j[aligned]]
    if len(t1) < cfg.min_matched_landmarks:
        return None
    gap = round(cfg.max_gap_seconds * cfg.sample_rate / cfg.hop_length)
    bounds = np.r_[0, np.flatnonzero(np.diff(t1) > gap) + 1, len(t1)]
    best = None
    for begin, end in zip(bounds, bounds[1:]):
        if end - begin < cfg.min_matched_landmarks:
            continue
        start, stop = int(t1[begin]), int(t2[begin:end].max()) + 1
        score = (stop - start, int(end - begin))
        if best is None or score > best[0]:
            best = score, start, stop
    if best is not None:
        return best[1], best[2], best[0][1], exact


def _correlation(src, dst, active):
    """Mean temporal Pearson correlation across nonconstant subbands."""
    if active.sum() < 4:
        return None
    a, b = src[active], dst[active]
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    aa, bb = (a * a).sum(axis=0), (b * b).sum(axis=0)
    valid = (aa > len(a) * 1e-6) & (bb > len(b) * 1e-6)
    if valid.sum() < 2:
        return None
    corr = (a * b).sum(axis=0)[valid] / np.sqrt(aa[valid] * bb[valid])
    return float(corr.mean().clip(-1, 1))


def _extend_edge(a, b, both, silent, start, step, cfg):
    """Walk outward in short windows, committing silence only when matching audio resumes."""
    fps = cfg.sample_rate / cfg.hop_length
    window = max(4, round(fps * 0.5))
    threshold = max(0.35, cfg.min_spectral_correlation - 0.15)
    edge = start
    pos = start + step
    while 0 <= pos < len(both):
        if not both[pos]:
            if not silent[pos] or abs(pos - edge) > round(fps * 0.5):
                break
            pos += step
            if not 0 <= pos < len(both) and abs(pos - step - edge) <= round(fps * 0.35):
                edge = pos - step
            continue
        # Use the outward window so unrelated audio beyond a cut cannot
        # borrow high correlation from the already verified interior.
        stop = pos + step * (window - 1)
        lo, hi = max(0, min(pos, stop)), min(len(both), max(pos, stop) + 1)
        # Very short edges have too little temporal variation for Pearson.
        # Check each remaining active frame using its own spectral shape.
        corr = None if hi - lo <= round(fps * 0.35) else _correlation(a[lo:hi], b[lo:hi], both[lo:hi])
        if corr is None:
            x, y = a[pos], b[pos]
            norm = float(np.linalg.norm(x) * np.linalg.norm(y))
            corr = float(x @ y) / norm if norm else 0.0
        if corr < threshold:
            break
        edge = pos
        pos += step
    return edge


def verify_contiguous_overlap(src_fp, dst_fp, approx_delta, cfg) -> Optional[VerifiedOverlap]:
    cluster = _aligned_cluster(src_fp.landmarks, dst_fp.landmarks, approx_delta, cfg)
    if cluster is None:
        return None
    start, end, count, exact = cluster
    offset = round(exact)
    lo, hi = max(0, offset), min(dst_fp.num_frames, src_fp.num_frames + offset)
    if hi <= lo:
        return None
    source, target = slice(lo - offset, hi - offset), slice(lo, hi)
    a = src_fp.subband_env[source].astype(np.float32)
    b = dst_fp.subband_env[target].astype(np.float32)
    src_active, dst_active = src_fp.active_mask[source], dst_fp.active_mask[target]
    both = src_active & dst_active
    region = slice(max(start, lo) - lo, min(end, hi) - lo)
    corr = _correlation(a[region], b[region], both[region])
    if corr is None or corr < cfg.min_spectral_correlation:
        return None
    silent = ~(src_active | dst_active)
    start = lo + _extend_edge(a, b, both, silent, region.start, -1, cfg)
    end = lo + _extend_edge(a, b, both, silent, region.stop - 1, 1, cfg)
    hop = cfg.hop_length / cfg.sample_rate
    offset_sec = exact * hop
    # Intersect both tracks on the target clock using the unrounded median offset.
    target_start = max(start * hop, offset_sec)
    target_end = min(dst_fp.duration_sec, end * hop + 0.5 * cfg.n_fft / cfg.sample_rate)
    if end == dst_fp.num_frames - 1:
        target_end = dst_fp.duration_sec
    target_end = min(target_end, src_fp.duration_sec + offset_sec)
    source_start = max(0.0, target_start - offset_sec)
    source_end = min(src_fp.duration_sec, target_end - offset_sec)
    duration = target_end - target_start
    if duration < cfg.min_overlap_seconds:
        return None
    return VerifiedOverlap(
        source_start,
        source_end,
        target_start,
        target_end,
        offset_sec,
        duration,
        min(1.0, duration / dst_fp.duration_sec),
        count,
        corr,
    )


def _spill(directory, prefix, values, partitions):
    order = np.argsort(partitions, kind="stable")
    ordered = partitions[order]
    cuts = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    for indices in np.split(order, cuts):
        if len(indices):
            with open(directory / f"{prefix}{partitions[indices[0]]}.bin", "ab") as stream:
                values[indices].tofile(stream)


class DiskAudioOverlapIndex:
    """Single-use external index. Only one posting partition or vote bucket is sorted at a time."""

    def __init__(self, cfg: FingerprintConfig, temp_dir=None):
        cfg.validate()
        self.cfg = cfg
        self.track_docs = array("Q")
        self.track_audios = array("I")
        self.locations = array("Q")
        self.silence = array("Q")
        self.repetitive = array("Q")
        self.suppressed_ubiquitous_by_track = []
        self.candidate_truncations_by_track = []
        self.suppressed_ubiquitous_landmarks = 0
        self.suppressed_ubiquitous_postings = 0
        self.index_disk_bytes = self.peak_scratch_bytes = 0
        self._buffer = np.empty(_BUFFER_SIZE, POSTING_DTYPE)
        self._used = 0
        self.scratch_dir = Path(tempfile.mkdtemp(prefix="dj_audio_overlap_", dir=temp_dir))
        try:
            self._tracks = open(self.scratch_dir / "tracks.bin", "w+b")
        except BaseException:
            shutil.rmtree(self.scratch_dir, ignore_errors=True)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            self._tracks.close()
        finally:
            shutil.rmtree(self.scratch_dir, ignore_errors=True)

    def _flush(self):
        if self._used:
            block = self._buffer[: self._used]
            partitions = landmark_shard_id(block["landmark"], self.cfg.num_index_partitions)
            _spill(self.scratch_dir, "postings_p", block, partitions)
            self.index_disk_bytes += block.nbytes
            self.peak_scratch_bytes += block.nbytes
            self._used = 0

    def add_track(self, doc_idx: int, audio_idx: int, fp: AudioFingerprint) -> int:
        tid = len(self.track_docs)
        self.track_docs.append(doc_idx)
        self.track_audios.append(audio_idx)
        self.silence.append(fp.suppressed_silence_frames)
        self.repetitive.append(fp.suppressed_repetitive_landmarks)
        self.suppressed_ubiquitous_by_track.append(0)
        self.candidate_truncations_by_track.append(0)
        blob = serialize_fingerprint(fp)
        self.locations.extend((self._tracks.tell(), len(blob)))
        self._tracks.write(blob)
        self.peak_scratch_bytes += len(blob)
        pos = 0
        while pos < len(fp.landmarks):
            chunk = fp.landmarks[pos : pos + len(self._buffer) - self._used]
            out = self._buffer[self._used : self._used + len(chunk)]
            out["landmark"], out["track_id"], out["frame"] = (
                chunk["landmark"],
                tid,
                chunk["frame"],
            )
            self._used += len(chunk)
            pos += len(chunk)
            if self._used == len(self._buffer):
                self._flush()
        return tid

    def _load(self, tid):
        offset, size = self.locations[2 * tid : 2 * tid + 2]
        self._tracks.seek(offset)
        return deserialize_fingerprint(self._tracks.read(size))

    def _vote_partition(self, path, max_df):
        records, hot, by_track = suppress_ubiquitous(np.fromfile(path, POSTING_DTYPE), max_df)
        self.suppressed_ubiquitous_landmarks += hot
        self.suppressed_ubiquitous_postings += sum(by_track.values())
        for tid, count in by_track.items():
            self.suppressed_ubiquitous_by_track[tid] += count
        for votes in emit_offset_votes(records, self.track_docs):
            _spill(
                self.scratch_dir,
                "votes_b",
                votes,
                votes["dst_track"] % self.cfg.num_index_partitions,
            )
            self.peak_scratch_bytes += votes.nbytes

    def find_overlaps(self):
        self._flush()
        self._tracks.flush()
        max_df = self.cfg.effective_max_df(len(self.track_docs))
        for path in sorted(self.scratch_dir.glob("postings_p*.bin")):
            self._vote_partition(path, max_df)

        overlaps = []
        load = lru_cache(maxsize=256)(self._load)
        try:
            for path in sorted(self.scratch_dir.glob("votes_b*.bin")):
                candidates, truncated = reduce_top_candidates(np.fromfile(path, VOTE_DTYPE), self.cfg)
                for tid, count in truncated.items():
                    self.candidate_truncations_by_track[tid] = count
                for src, dst, delta in candidates:
                    match = verify_contiguous_overlap(load(src), load(dst), delta, self.cfg)
                    if match is not None:
                        overlaps.append((src, dst, match))
        finally:
            load.cache_clear()
        return overlaps

    def statistics(self):
        return dict(
            num_tracks=len(self.track_docs),
            index_disk_bytes=self.index_disk_bytes,
            peak_scratch_bytes=self.peak_scratch_bytes,
            suppressed_silence_frames=sum(self.silence),
            suppressed_repetitive_landmarks=sum(self.repetitive),
            suppressed_ubiquitous_landmarks=self.suppressed_ubiquitous_landmarks,
            suppressed_ubiquitous_postings=self.suppressed_ubiquitous_postings,
            candidate_truncations=sum(self.candidate_truncations_by_track),
        )


def resolve_overlaps_and_audit(
    audio_counts,
    track_docs,
    track_audios,
    overlaps,
    action,
    min_full_coverage_ratio,
    source_ids=None,
    *,
    silence=(),
    repetitive=(),
    ubiquitous=(),
    truncations=(),
):
    """Resolve verified track pairs in row order. Never remove against a removed source."""
    records = [
        dict(
            audio_count=count,
            matches=[],
            removed_eligible=False,
            suppressed_counts=dict(
                silence_frames=0,
                repetitive_landmarks=0,
                ubiquitous_landmarks=0,
                candidate_truncations=0,
            ),
        )
        for count in audio_counts
    ]
    for tid, doc in enumerate(track_docs):
        counts = records[doc]["suppressed_counts"]
        if len(silence):
            counts["silence_frames"] += int(silence[tid])
        if len(repetitive):
            counts["repetitive_landmarks"] += int(repetitive[tid])
        if len(ubiquitous):
            counts["ubiquitous_landmarks"] += int(ubiquitous[tid])
        if len(truncations):
            counts["candidate_truncations"] += int(truncations[tid])
    for src, dst, overlap in overlaps:
        source, target = int(track_docs[src]), int(track_docs[dst])
        if source >= target:
            continue
        records[target]["matches"].append(
            dict(
                source_doc_idx=source,
                source_doc_id=source_ids[source] if source_ids is not None else None,
                source_audio_idx=int(track_audios[src]),
                target_audio_idx=int(track_audios[dst]),
                **asdict(overlap),
            )
        )

    keep, retained, removed = [], set(), {}
    for doc, record in enumerate(records):
        matches = record["matches"]
        matches.sort(
            key=lambda m: (
                m["target_audio_idx"],
                m["source_doc_idx"],
                m["source_audio_idx"],
            )
        )
        source = next(
            (
                m["source_doc_idx"]
                for m in matches
                if m["target_audio_idx"] == 0
                and m["source_doc_idx"] in retained
                and m["target_coverage"] >= min_full_coverage_ratio
            ),
            None,
        )
        record["removed_eligible"] = record["audio_count"] == 1 and source is not None
        drop = action == "remove" and record["removed_eligible"]
        keep.append(not drop)
        if drop:
            removed[doc] = source
        else:
            retained.add(doc)
    return keep, records, removed
