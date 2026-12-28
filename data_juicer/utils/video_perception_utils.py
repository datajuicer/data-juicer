"""Frame grouping shared by video perception mappers."""

import os
from hashlib import sha256


def get_video_frame_groups(sample, frame_field, video_key, extractor):
    """Return ordered frame paths per video, using the extractor's actual output."""
    frames = sample.get(frame_field)
    if frames is None and sample.get(video_key):
        extracted = extractor.process_single({video_key: list(sample[video_key])})
        frames = extracted[frame_field]
    if not frames:
        return []
    if isinstance(frames[0], (str, os.PathLike)):
        frames = [frames]
    groups = []
    for group in frames:
        if not isinstance(group, (list, tuple)) or any(not isinstance(p, (str, os.PathLike)) for p in group):
            raise ValueError("Video frames must be paths grouped by video, or one flat list of paths.")
        groups.append([os.fspath(p) for p in group])
    return groups


def get_video_visualization_dir(root, operator, paths, video_index):
    """Keep artifacts from different input sequences and operators separate."""
    digest = sha256("\0".join(paths).encode()).hexdigest()[:16]
    directory = os.path.join(root, operator, f"{video_index}_{digest}")
    os.makedirs(directory, exist_ok=True)
    return directory


def get_video_output_features(input_features, tag_field_name, output_feature, *, numeric_casts=()):
    """Keep video result types stable when an HF writer sees empty samples first."""
    if input_features is None:
        return None
    from copy import deepcopy

    from datasets import Features, List, Value

    from data_juicer.utils.constant import Fields

    def merge(existing, requested, path):
        if existing is None or existing == Value("null"):
            return requested
        if existing == requested:
            return existing
        if isinstance(existing, dict) and isinstance(requested, dict):
            return {
                **existing,
                **{key: merge(existing.get(key), value, f"{path}.{key}") for key, value in requested.items()},
            }
        if isinstance(existing, List) and isinstance(requested, List) and existing.length == requested.length:
            return List(merge(existing.feature, requested.feature, f"{path}[]"), length=existing.length)
        if isinstance(existing, Value) and isinstance(requested, Value):
            if (existing.dtype, requested.dtype) in numeric_casts:
                return requested
        raise ValueError(
            f"Incompatible cached video output at {path}: found {existing!r}, expected {requested!r}. "
            "Keep the original output settings, convert the cached values, or use a different tag_field_name."
        )

    features = deepcopy(input_features)
    meta = features.get(Fields.meta, {})
    if not isinstance(meta, dict):
        return None
    path = f"{Fields.meta}.{tag_field_name}"
    features[Fields.meta] = {**meta, tag_field_name: merge(meta.get(tag_field_name), output_feature, path)}
    return Features(features)


def nested_video_feature(dtype, dimensions=1):
    """Describe a variable-size numeric/string result without fixed frame counts."""
    from datasets import List, Value

    feature = Value(dtype)
    for _ in range(dimensions):
        feature = List(feature)
    return feature
