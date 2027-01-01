import sys
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Union

from loguru import logger

from data_juicer.utils.constant import Fields, HashKeys
from data_juicer.utils.lazy_loader import LazyLoader

from ..base_op import Filter

ray = LazyLoader("ray")
redis = LazyLoader("redis")

MERSENNE_PRIME = (1 << 61) - 1


class DedupSet:
    def __init__(self):
        self.owners = {}

    def is_unique(self, key):
        if key not in self.owners:
            self.owners[key] = None
            return True
        return False

    def is_unique_batch(self, keys: list[str], claim=None) -> list[bool]:
        if claim is None:
            return [self.is_unique(key) for key in keys]
        return [self.owners.setdefault(key, claim) == claim for key in keys]


def get_remote_dedup_set():
    """Get the remote version of DedupSet with Ray decorator applied at runtime."""
    return ray.remote(scheduling_strategy="SPREAD")(DedupSet)


class Backend(ABC):
    """
    Backend for deduplicator.
    """

    @abstractmethod
    def __init__(self, *args, **kwargs):
        pass

    @abstractmethod
    def is_unique(self, md5_value: str):
        pass

    @abstractmethod
    def is_unique_batch(self, keys: list[str], claim=None) -> list[bool]:
        """Claim keys in order and return one flag per input key.

        With a claim, keys must be distinct, and replaying the claim returns its first outcome.
        """
        pass


class ActorBackend(Backend):
    """
    Ray actor backend for deduplicator.
    Uses lazy initialization to defer actor creation until first use,
    allowing the cluster to autoscale before actors consume resources.
    """

    def __init__(self, dedup_set_num: Union[int, str], RemoteDedupSet=None):
        # Store config but don't create actors yet
        # dedup_set_num can be int or "auto"
        self._dedup_set_num_config = dedup_set_num
        self._RemoteDedupSet = RemoteDedupSet
        self._dedup_sets = None  # Lazy - created on first use
        self._actual_dedup_set_num = None

    @property
    def dedup_set_num(self):
        """Get actual dedup_set_num, calculating from cluster resources if 'auto'."""
        if self._actual_dedup_set_num is None:
            if self._dedup_set_num_config == "auto":
                self._actual_dedup_set_num = max(1, int(ray.cluster_resources().get("CPU", 1) / 2))
            else:
                self._actual_dedup_set_num = int(self._dedup_set_num_config)
        return self._actual_dedup_set_num

    def _ensure_actors(self):
        """Create actors on first use when cluster has scaled."""
        if self._dedup_sets is None:
            RemoteDedupSet = self._RemoteDedupSet or get_remote_dedup_set()
            self._dedup_sets = [RemoteDedupSet.remote() for _ in range(self.dedup_set_num)]

    def prepare_for_ray_execution(self):
        """Create shared actors before this backend is serialized to Ray tasks."""
        self._ensure_actors()

    def is_unique(self, md5_value: str):
        return self.is_unique_batch([md5_value])[0]

    def is_unique_batch(self, keys: list[str], claim=None) -> list[bool]:
        self._ensure_actors()
        indices_by_shard = defaultdict(list)
        for index, key in enumerate(keys):
            dedup_set_id = int.from_bytes(key.encode(), byteorder="little") % MERSENNE_PRIME % self.dedup_set_num
            indices_by_shard[dedup_set_id].append(index)

        refs = [
            self._dedup_sets[shard].is_unique_batch.remote([keys[i] for i in indices], claim)
            for shard, indices in indices_by_shard.items()
        ]
        results = [False] * len(keys)
        for indices, flags in zip(indices_by_shard.values(), ray.get(refs), strict=True):
            for index, flag in zip(indices, flags, strict=True):
                results[index] = flag
        return results


class RedisBackend(Backend):
    """
    Redis backend for deduplicator.
    """

    def __init__(self, redis_address: str):
        self.redis_address = redis_address
        self.redis_client = redis.from_url(url=self.redis_address)
        self.redis_client.flushdb(0)

    def __getstate__(self):
        # Ray workers need their own connection pool, without flushing shared state.
        return {"redis_address": self.redis_address}

    def __setstate__(self, state):
        self.redis_address = state["redis_address"]
        self.redis_client = redis.from_url(url=self.redis_address)

    def is_unique(self, md5_value: str):
        return bool(self.redis_client.setnx(md5_value, 1))

    def is_unique_batch(self, keys: list[str], claim=None) -> list[bool]:
        with self.redis_client.pipeline(transaction=False) as pipe:
            if claim is None:
                for key in keys:
                    pipe.setnx(key, 1)
                return [bool(flag) for flag in pipe.execute()]
            for key in keys:
                pipe.setnx(key, claim)
                pipe.get(key)
            return [owner == claim.encode() for owner in pipe.execute()[1::2]]


class RayBasicDeduplicator(Filter):
    """
    A basic exact matching deduplicator for RAY.
    Although its functionality is deduplication,
    it is implemented as Filter sub-class.
    """

    # TODO: Set a more reasonable value
    EMPTY_HASH_VALUE = "EMPTY"
    _batched_op = True
    _supported_exec_modes = ("ray", "ray_partitioned")

    def __init__(
        self,
        backend: str = "ray_actor",
        redis_address: str = "redis://localhost:6379",
        dedup_set_num: Union[int, str] = "auto",
        *args,
        **kwargs,
    ):
        """
        Initialization.
        :param backend: the backend for dedup, either 'ray_actor' or 'redis'
        :param redis_address: the address of redis server
        :param dedup_set_num: number of dedup set actors, or 'auto' to use CPU/2
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.redis_address = redis_address
        self.backend = backend
        if backend == "ray_actor":
            # Pass dedup_set_num directly - ActorBackend handles "auto" lazily
            self.backend = ActorBackend(dedup_set_num)
        elif backend == "redis":
            # TODO: add a barrier to ensure that flushdb is performed before
            # the operator is called
            self.backend = RedisBackend(redis_address)
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def _prepare_for_ray_map_batches(self):
        if isinstance(self.backend, ActorBackend):
            self.backend.prepare_for_ray_execution()
        return True

    def _next_claim(self):
        """Name this batch by Ray task ID and batch ordinal so task retries replay the same claim."""
        if isinstance(ray, LazyLoader) and "ray" not in sys.modules:
            return None
        task_id = ray.get_runtime_context().get_task_id() if ray.is_initialized() else None
        if task_id is None:
            return None
        if getattr(self, "_claim_task_id", None) != task_id:
            self._claim_task_id = task_id
            self._claim_count = 0
        self._claim_count += 1
        return f"{task_id}:{self._claim_count}"

    def calculate_hash(self, sample, context=False):
        """Calculate hash value for the sample, or None if the sample has
        nothing to deduplicate on (e.g. no image), which keeps it."""
        raise NotImplementedError

    def compute_stats_single(self, sample, context=False):
        # compute hash
        md5_value = self.calculate_hash(sample, context)
        # check existing
        sample[HashKeys.is_unique] = md5_value is None or self.backend.is_unique(md5_value)
        return sample

    def compute_stats_batched(self, samples, context=False):
        first_indices = {}
        flags = []
        failed = set()
        for index, values in enumerate(zip(*samples.values(), strict=True)):
            sample = dict(zip(samples, values))
            try:
                key = self.calculate_hash(sample, context)
            except Exception:
                if not self.skip_op_error:
                    raise
                # The batch-level error wrapper would discard valid neighbors too.
                logger.exception(f"Skipping sample {index} in {self._name} after a hashing error")
                failed.add(index)
                continue
            if context and Fields.context in samples:
                samples[Fields.context][index] = sample[Fields.context]
            if key is not None:
                first_indices.setdefault(key, len(flags))
            flags.append(key is None)

        if failed:
            samples = {key: [v for i, v in enumerate(column) if i not in failed] for key, column in samples.items()}

        # Later copies stay False even if the first occurrence lost to another worker.
        if first_indices:
            unique = self.backend.is_unique_batch(list(first_indices), self._next_claim())
            for index, flag in zip(first_indices.values(), unique, strict=True):
                flags[index] = flag
        samples[HashKeys.is_unique] = flags
        return samples

    def process_batched(self, samples):
        return samples[HashKeys.is_unique]

    def process_single(self, sample):
        return sample[HashKeys.is_unique]
