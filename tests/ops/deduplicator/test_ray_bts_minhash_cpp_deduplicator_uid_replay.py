import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data_juicer.utils.unittest_utils import TEST_TAG as op_test_tag


class RayBTSMinhashCppUIDReplayTest(unittest.TestCase):
    @op_test_tag("ray")
    def test_filter_uses_the_checkpoint_listing_seen_by_hashing(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        import ray

        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as minhash_module,
        )
        from data_juicer.utils.constant import HashKeys

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        records = [{"text": "abcdefghij", "id": 1}, {"text": "zyxwvutsrq", "id": 2}]
        merged = minhash_module.RayBTSMinhashCppDeduplicator.merge

        for change in ("missing", "extra"):
            with self.subTest(change=change), TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir:

                def change_checkpoint(operator):
                    merged(operator)
                    files = sorted((Path(work_dir) / ".tmp").rglob("*.parquet"))
                    self.assertEqual(len(files), 2)
                    if change == "missing":
                        files[0].rename(Path(work_dir) / "removed.parquet")
                    else:
                        extra = pa.Table.from_pylist([{"text": "late checkpoint row", "id": 3, HashKeys.uid: 1 << 60}])
                        pq.write_table(extra, files[0].with_name("late.parquet"))

                operator = minhash_module.RayBTSMinhashCppDeduplicator(
                    work_dir=work_dir,
                    tokenization="character",
                    window_size=3,
                    num_permutations=16,
                    num_bands=4,
                    num_rows_per_band=4,
                    union_find_parallel_num=1,
                )
                source = ray.data.from_arrow([pa.Table.from_pylist([record]) for record in records])
                with patch.object(type(operator), "merge", change_checkpoint):
                    filtered = operator.run(source)
                if change == "missing":
                    with self.assertRaisesRegex(Exception, "FileNotFound|does not exist|No such file"):
                        filtered.take_all()
                else:
                    self.assertCountEqual(filtered.take_all(), records)

    @op_test_tag("ray")
    def test_empty_uid_checkpoint_requires_a_successful_zero_row_write(self):
        import pyarrow as pa
        import ray

        from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as minhash_module

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        def fail_upstream(batch):
            raise ValueError("intentional upstream block failure")

        context = ray.data.DataContext.get_current()
        self.addCleanup(setattr, context, "max_errored_blocks", context.max_errored_blocks)
        context.max_errored_blocks = 0
        data = ray.data.from_arrow(pa.table({"text": ["source record"], "id": [1]}))
        empty = data.filter(lambda row: False)
        bad = data.map_batches(fail_upstream, batch_format="pyarrow")
        write_datasink = ray.data.Dataset.write_datasink

        def lose_written_files(dataset, sink, **kwargs):
            write_datasink(dataset, sink, **kwargs)
            checkpoint = Path(sink.path)
            checkpoint.rename(checkpoint.with_suffix(".moved"))

        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir:
            op = minhash_module.RayBTSMinhashCppDeduplicator(
                work_dir=work_dir,
                tokenization="character",
                window_size=3,
                num_permutations=16,
                num_bands=4,
                num_rows_per_band=4,
                union_find_parallel_num=1,
            )
            self.assertEqual(op.run(empty).count(), 0)
            with self.assertRaisesRegex(Exception, "intentional upstream block failure"):
                op.run(bad)
            bad = ray.data.Dataset.copy(bad, _deep_copy=True)
            bad.context.max_errored_blocks = -1
            allowed = op.run(bad)
            self.assertEqual(allowed.count(), 0)
            self.assertEqual(allowed.context.max_errored_blocks, -1)
            self.assertEqual(context.max_errored_blocks, 0)
            root = Path(work_dir) / ".tmp" / ray.get_runtime_context().get_job_id()
            self.assertFalse(list(root.rglob("*.parquet")))

            with (
                patch.object(ray.data.Dataset, "write_datasink", lose_written_files),
                self.assertRaises(FileNotFoundError),
            ):
                op.run(data)

            two_blocks = ray.data.from_arrow(
                [pa.table({"text": ["first document"]}), pa.table({"text": ["second document"]})]
            )

            def lose_one_file(dataset, sink, **kwargs):
                write_datasink(dataset, sink, **kwargs)
                files = sorted(Path(sink.path).rglob("*.parquet"))
                self.assertEqual(len(files), 2)
                files[0].rename(files[0].with_suffix(".moved"))

            with (
                patch.object(ray.data.Dataset, "write_datasink", lose_one_file),
                self.assertRaisesRegex(RuntimeError, "hashed 1 of 2 committed rows"),
            ):
                op.run(two_blocks)

    @op_test_tag("ray")
    def test_uid_checkpoint_rejects_partial_input_after_upstream_skips(self):
        import pyarrow as pa
        import ray

        from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as minhash_module

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        @ray.remote
        class RejectThreeRows:
            def __init__(self, start_id=0):
                self.next_id = start_id

            @ray.method(num_returns=2)
            def get_next_id(self, count):
                if count == 3:
                    raise RuntimeError("failed to allocate checkpoint UIDs")
                first = self.next_id
                self.next_id += count
                return first, self.next_id

        def skip_upstream(batch):
            if batch["text"][0].as_py() == "discard at source":
                raise RuntimeError("allow this upstream block to be skipped")
            return batch

        good = ["healthy row", "second survivor"]
        source = ray.data.from_arrow(
            [pa.table({"text": [word] * size}) for word, size in zip(["discard at source", *good], (4, 3, 2))]
        )
        context = ray.data.DataContext.get_current()
        original_default = context.max_errored_blocks
        self.addCleanup(setattr, context, "max_errored_blocks", original_default)
        context.max_errored_blocks = 0
        source.context.max_errored_blocks = 1
        upstream = source.map_batches(skip_upstream, batch_format="pyarrow")
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir:
            operator = minhash_module.RayBTSMinhashCppDeduplicator(
                work_dir=work_dir,
                tokenization="character",
                window_size=3,
                num_permutations=16,
                num_bands=4,
                num_rows_per_band=4,
                union_find_parallel_num=1,
            )
            with (
                patch.object(minhash_module, "define_id_generator", return_value=RejectThreeRows),
                self.assertRaisesRegex(Exception, "failed to allocate checkpoint UIDs"),
            ):
                operator.run(source)
            root = Path(work_dir) / ".tmp" / ray.get_runtime_context().get_job_id()
            self.assertFalse(root.exists() and any(root.iterdir()))
            self.assertEqual(source.context.max_errored_blocks, 1)
            result = operator.run(upstream)
            self.assertEqual(result.context.max_errored_blocks, 1)
            self.assertCountEqual(result.take_all(), [{"text": word} for word in good])
            self.assertEqual(upstream.context.max_errored_blocks, 1)
            self.assertEqual(context.max_errored_blocks, 0)

            context.max_errored_blocks = 1
            source.context.max_errored_blocks = 0
            strict = operator.run(source)
            self.assertEqual(strict.context.max_errored_blocks, 0)
            self.assertEqual(context.max_errored_blocks, 1)
            self.assertCountEqual(strict.take_all(), [{"text": word} for word in ["discard at source", *good]])

    @op_test_tag("ray")
    def test_lazy_filter_propagates_errors_without_changing_the_input_context(self):
        import ray

        from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as minhash_module

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        rejected_text = "filter checkpoint block" * 4
        other_text = "healthy checkpoint block" * 4

        class FailOneFilterBlock(minhash_module.MinhashFilter):
            def __call__(self, samples):
                if samples["text"][0].as_py() == rejected_text:
                    raise RuntimeError("Injected lazy MinHash filter failure")
                return super().__call__(samples)

        context = ray.data.DataContext.get_current()
        previous = context.max_errored_blocks
        try:
            context.max_errored_blocks = -1
            rows = [{"text": rejected_text}] * 4 + [{"text": other_text}] * 4
            source = ray.data.from_items(rows, override_num_blocks=2)
            with TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir:
                operator = minhash_module.RayBTSMinhashCppDeduplicator(
                    work_dir=work_dir,
                    tokenization="character",
                    window_size=3,
                    num_permutations=16,
                    num_bands=4,
                    num_rows_per_band=4,
                    union_find_parallel_num=1,
                )
                pending = operator.run(source)
                root = Path(work_dir) / ".tmp" / ray.get_runtime_context().get_job_id()
                checkpoints = set(root.iterdir())
                with (
                    patch.object(minhash_module, "MinhashFilter", FailOneFilterBlock),
                    self.assertRaisesRegex(Exception, "Injected lazy MinHash filter failure"),
                ):
                    operator.run(source)
                self.assertEqual(context.max_errored_blocks, -1)
                self.assertEqual(source.context.max_errored_blocks, -1)
                self.assertEqual(pending.context.max_errored_blocks, -1)
                self.assertEqual(set(root.iterdir()), checkpoints)
                self.assertCountEqual(pending.take_all(), [{"text": rejected_text}, {"text": other_text}])
        finally:
            context.max_errored_blocks = previous

    @op_test_tag("ray")
    def test_run_rejects_a_skipped_hash_block(self):
        import ray

        from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as minhash_module

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        rejected_text = "first checkpoint block" * 4

        class SkipOneHashBlock(minhash_module.MinhashCalculator):
            def calc_minhash(self, text_list, uids, thread_num=4):
                if text_list[0].as_py() == rejected_text:
                    raise RuntimeError("Injected hash failure before band submission")
                return super().calc_minhash(text_list, uids, thread_num)

        rows = [{"text": rejected_text}] * 4 + [{"text": "other checkpoint block" * 4}] * 4
        source = ray.data.from_items(rows, override_num_blocks=2)
        context = ray.data.DataContext.get_current()
        previous = context.max_errored_blocks
        try:
            context.max_errored_blocks = -1
            source.context.max_errored_blocks = -1
            with (
                TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir,
                patch.object(minhash_module, "MinhashCalculator", SkipOneHashBlock),
            ):
                operator = minhash_module.RayBTSMinhashCppDeduplicator(
                    work_dir=work_dir,
                    tokenization="character",
                    window_size=3,
                    num_permutations=16,
                    num_bands=4,
                    num_rows_per_band=4,
                    union_find_parallel_num=1,
                )
                with self.assertRaisesRegex(RuntimeError, "hashed 4 of 8 committed rows"):
                    operator.run(source)
                root = Path(work_dir) / ".tmp" / ray.get_runtime_context().get_job_id()
                self.assertEqual(list(root.iterdir()), [])
        finally:
            context.max_errored_blocks = previous

    @op_test_tag("ray")
    def test_failed_run_removes_only_its_checkpoint(self):
        import ray

        from data_juicer.ops.deduplicator.ray_bts_minhash_cpp_deduplicator import (
            RayBTSMinhashCppDeduplicator,
        )

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        expected = [{"text": "a" * 16}, {"text": "b" * 16}]
        source = ray.data.from_items([expected[0], *expected], override_num_blocks=1)
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir:
            operator = RayBTSMinhashCppDeduplicator(
                work_dir=work_dir,
                tokenization="character",
                window_size=3,
                num_permutations=16,
                num_bands=4,
                num_rows_per_band=4,
                union_find_parallel_num=1,
            )
            pending = operator.run(source)
            root = Path(work_dir) / ".tmp" / ray.get_runtime_context().get_job_id()
            owned_checkpoints = set(root.iterdir())
            self.assertEqual(len(owned_checkpoints), 1)
            with (
                patch.object(RayBTSMinhashCppDeduplicator, "merge", side_effect=RuntimeError("merge failed")),
                self.assertRaisesRegex(RuntimeError, "merge failed"),
            ):
                operator.run(source)
            self.assertEqual(set(root.iterdir()), owned_checkpoints)
            self.assertCountEqual(pending.take_all(), expected)

    def test_calc_minhash_batch_uses_explicit_noncontiguous_uids(self):
        from data_juicer.ops.deduplicator.minhash import calc_minhash_batch_c

        tokens = [["a"], [], ["b"]]
        settings = ([1, 3], [0, 0], b"empty", [(0, 1), (1, 2)], 4, 2)
        supplied = [2049, (1 << 62) + 1, 1]
        contiguous = calc_minhash_batch_c(tokens, 0, *settings)
        actual = calc_minhash_batch_c(tokens, supplied, *settings)
        self.assertCountEqual(actual, [(partition, key, supplied[uid]) for partition, key, uid in contiguous])
        with self.assertRaisesRegex(ValueError, "one UID per document"):
            calc_minhash_batch_c(tokens, supplied[:2], *settings)

    @op_test_tag("ray")
    def test_hash_retry_reuses_committed_uids(self):
        import ray

        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as minhash_module,
        )

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        class RetryAfterBands(RuntimeError):
            pass

        @ray.remote(num_cpus=0)
        class Attempts:
            def __init__(self):
                self.uids_by_batch = {}
                self.failed_batch = None

            def record(self, task, texts, uids):
                batch = (task, tuple(texts))
                self.uids_by_batch.setdefault(batch, []).append(list(uids))
                if self.failed_batch is not None:
                    return False
                self.failed_batch = batch
                return True

            def history(self):
                return self.uids_by_batch[self.failed_batch]

        attempts = Attempts.remote()

        class RetryOneBatch(minhash_module.MinhashCalculator):
            def calc_minhash(self, text_list, uids, thread_num=4):
                super().calc_minhash(text_list, uids, thread_num)
                if isinstance(uids, int):
                    uids = range(uids, uids + len(text_list))
                task = ray.get_runtime_context().get_task_id()
                if ray.get(attempts.record.remote(task, text_list.to_pylist(), uids)):
                    raise RetryAfterBands("retry after sending C++ MinHash bands")

        expected = [
            {"body": "abcdefghij" * 3, "payload": "first"},
            {"body": "klmnopqrst" * 3, "payload": "second"},
        ]
        duplicates = [{**row, "body": row["body"] + "!"} for row in expected]
        source = ray.data.from_items(expected + duplicates, override_num_blocks=1)
        context = ray.data.DataContext.get_current()
        previous = context.actor_task_retry_on_errors
        try:
            context.actor_task_retry_on_errors = [RetryAfterBands]
            with (
                TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir,
                patch.object(minhash_module, "MinhashCalculator", RetryOneBatch),
            ):
                op = minhash_module.RayBTSMinhashCppDeduplicator(
                    work_dir=work_dir,
                    text_key="body",
                    ignore_pattern="!",
                    tokenization="character",
                    window_size=3,
                    num_permutations=16,
                    num_bands=4,
                    num_rows_per_band=4,
                    union_find_parallel_num=1,
                )
                self.assertCountEqual(op.run(source).take_all(), expected)
                attempts_seen = ray.get(attempts.history.remote())
                self.assertEqual(len(attempts_seen), 2)
                self.assertEqual(attempts_seen[0], attempts_seen[1])
        finally:
            context.actor_task_retry_on_errors = previous
            ray.kill(attempts)


if __name__ == "__main__":
    unittest.main()
