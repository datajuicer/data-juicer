from contextlib import ExitStack, contextmanager
from functools import wraps

from data_juicer.utils.constant import Fields
from data_juicer.utils.mm_utils import load_mm_bytes_from_sample


def _media_hash_dispatch(op, media_key):
    mapped = op.compute_hash

    @wraps(mapped)
    def compute_hash(sample, *args, **kwargs):
        # The generic single-map wrapper treats equal-length list columns as
        # a batch. A media-only row has flat slots, a batch has nested slots.
        paths = sample.get(media_key) if isinstance(sample, dict) else None
        if (
            isinstance(paths, list)
            and (not paths or isinstance(paths[0], (str, bytes)))
            and all(isinstance(value, list) and len(value) == len(paths) for value in sample.values())
        ):
            return op._compute_hash(sample.copy(), *args, **kwargs)
        return mapped(sample, *args, **kwargs)

    return compute_hash


@contextmanager
def _load_media_slots(sample, context, paths, bytes_key, load, close):
    """Preserve slot order while loading each distinct source once."""
    cache = sample.setdefault(Fields.context, {}) if context else {}
    slots = []
    media = {}
    with ExitStack() as cleanup:
        for index, path in enumerate(paths):
            payload = load_mm_bytes_from_sample(sample, index, bytes_key)
            # A path can be a placeholder shared by unrelated byte payloads.
            key = path if payload is None else (bytes_key, payload)
            slots.append(key)
            if key in media:
                continue
            item = cache.get(key)
            if item is None:
                item = load(path if payload is None else payload)
                cleanup.callback(close, item)
            media[key] = item

        yield slots, media
        # Transfer ownership only after hashing succeeds. A failed load or
        # hash must release new handles without closing borrowed ones.
        if context:
            cache.update(media)
            cleanup.pop_all()
