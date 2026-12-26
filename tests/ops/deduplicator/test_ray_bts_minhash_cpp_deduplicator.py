import importlib.machinery
import os
import subprocess
import sys
import sysconfig
import tempfile
import unittest
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from data_juicer.utils.unittest_utils import TEST_TAG


class RayBTSMinhashCppDeduplicatorTest(unittest.TestCase):

    def test_calc_minhash_batch_with_multiple_threads(self):
        from data_juicer.ops.deduplicator.minhash import calc_minhash_batch_c

        pairs = calc_minhash_batch_c(
            [["a"], []],
            10,
            [1, 3],
            [0, 0],
            b"empty",
            [(0, 1), (1, 2)],
            4,
            2,
        )

        self.assertCountEqual(
            pairs,
            [
                (0, b"\x00\x00\x00\x00\x00\x00\x00\x00", 10),
                (0, b"\x01\x00\x00\x00\x00\x00\x00\x00", 10),
                (3, b"empty", 11),
            ],
        )

    def test_extension_installation(self):
        import data_juicer
        from data_juicer.ops.deduplicator import minhash, tokenize

        for module in (minhash, tokenize):
            self.assertTrue(any(module.__file__.endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES))
        if sys.flags.isolated:
            installed = Path(sysconfig.get_path("platlib")).resolve()
            for module in (data_juicer, minhash, tokenize):
                self.assertTrue(Path(module.__file__).resolve().is_relative_to(installed))
        if os.environ.get("RELEASE_TAG"):
            self.assertEqual(data_juicer.__version__, os.environ["RELEASE_TAG"].removeprefix("v"))

    def test_calculator_uses_both_extensions(self):
        import pyarrow as pa

        from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as cpp

        for mode, duplicate, distinct in (
            ("space", "Today is Sunday and a happy day", "Scientists study distant planets with powerful telescopes"),
            ("character", "你好，请问你是谁", "欢迎来到阿里巴巴通义实验室！"),
        ):
            for threads in (1, 2):
                with self.subTest(tokenization=mode, threads=threads):
                    fake_ray = MagicMock()
                    fake_ray.get.side_effect = lambda value: value
                    hash_aggregator = MagicMock()
                    with patch.object(cpp, "ray", fake_ray):
                        calculator = cpp.MinhashCalculator(
                            {"node": MagicMock()},
                            {"node": [hash_aggregator]},
                            32,
                            4,
                            8,
                            1,
                            "text",
                            tokenization=mode,
                            window_size=2,
                        )
                        calculator.calc_minhash(pa.array([duplicate, duplicate, distinct, ""]), 10, thread_num=threads)
                    pairs, duplicate_links = hash_aggregator.set_hash_pairs.remote.call_args.args
                    signatures = {
                        uid: {(partition, signature) for partition, signature, row_uid in pairs if row_uid == uid}
                        for uid in range(10, 14)
                    }
                    # Exact-text duplicates are hashed once and reported as
                    # (uid, anchor) links instead of repeated band signatures.
                    self.assertEqual(len(pairs), 9)
                    self.assertEqual(list(duplicate_links), [(11, 10)])
                    for uid, anchor in duplicate_links:
                        signatures[uid] = signatures[anchor]
                    self.assertEqual(signatures[10], signatures[11])
                    self.assertNotEqual(signatures[10], signatures[12])
                    self.assertEqual(signatures[13], {(0, calculator.empty_hash_value)})

    def test_filter_preserves_unsorted_uid_order(self):
        import numpy as np
        import pyarrow as pa
        from bitarray import bitarray

        from data_juicer.ops.deduplicator import ray_bts_minhash_cpp_deduplicator as cpp
        from data_juicer.utils.constant import HashKeys

        for uids in ([0, 1, 2], [2, 0, 1], [2049, 2048, 1, 0, 4096], [0, 2048, 1, 2049, 4096], [1, 2049]):
            with self.subTest(uids=uids):
                fake_ray = MagicMock()
                fake_ray.get.side_effect = lambda value: value

                def remain_mask(uid_div, membership):
                    mods = np.flatnonzero(membership.tolist())
                    return bitarray([uid_div * cpp.BATCH_SIZE + int(mod) not in (1, 2049) for mod in mods])

                union_find = MagicMock()
                union_find.remain_mask.remote.side_effect = remain_mask
                table = pa.table({"text": [str(uid) for uid in uids], HashKeys.uid: uids})
                with patch.object(cpp, "ray", fake_ray):
                    result = cpp.MinhashFilter([union_find], 4, 1)(table)
                self.assertEqual(result.to_pylist(), [{"text": str(uid)} for uid in uids if uid not in (1, 2049)])

    def test_installed_smoke_runs_in_a_subprocess(self):
        with patch.object(subprocess, "run") as run:
            self.test_installed_cpp_deduplication()
        command = run.call_args.args[0]
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(command[-1], "--native-wheel-smoke")
        self.assertEqual("-I" in command, bool(sys.flags.isolated))
        self.assertTrue(run.call_args.kwargs["check"])
        work = Path(run.call_args.kwargs["cwd"]).resolve()
        self.assertNotEqual(work, Path(__file__).resolve().parent)
        package_root = Path(run.call_args.kwargs["env"]["PYTHONPATH"].split(os.pathsep)[0])
        self.assertFalse(work.is_relative_to(package_root))

    @TEST_TAG("ray")
    def test_installed_cpp_deduplication(self):
        import data_juicer

        command = [sys.executable]
        if sys.flags.isolated:
            command.append("-I")
        command.extend([str(Path(__file__).resolve()), "--native-wheel-smoke"])
        env = os.environ.copy()
        package_root = str(Path(data_juicer.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join([package_root, *(str(Path(path).resolve()) for path in sys.path if path)])
        with tempfile.TemporaryDirectory(dir="/tmp" if os.name == "posix" else None) as work:
            subprocess.run(command, check=True, cwd=work, env=env)

    def _check_installed_cpp_deduplication(self):
        import ray
        import ray.data

        from data_juicer.core.data.ray_dataset import RayDataset
        from data_juicer.ops.deduplicator.ray_bts_minhash_cpp_deduplicator import (
            RayBTSMinhashCppDeduplicator,
        )

        for mode, duplicate, distinct in (
            ("space", "Today is Sunday and a happy day", "Scientists study distant planets with powerful telescopes"),
            ("character", "你好，请问你是谁", "欢迎来到阿里巴巴通义实验室！"),
        ):
            with (
                self.subTest(tokenization=mode),
                tempfile.TemporaryDirectory(dir="/tmp" if os.name == "posix" else None) as work,
            ):
                try:
                    ray.init(
                        address="local",
                        num_cpus=8,
                        namespace=uuid.uuid4().hex,
                        include_dashboard=False,
                        object_store_memory=128 * 1024 * 1024,
                        _temp_dir=os.path.join(work, "ray"),
                    )
                    op = RayBTSMinhashCppDeduplicator(
                        tokenization=mode,
                        window_size=2,
                        num_permutations=32,
                        num_bands=4,
                        num_rows_per_band=8,
                        union_find_parallel_num=1,
                        work_dir=work,
                    )
                    dataset = RayDataset(
                        ray.data.from_items([{"text": text} for text in (duplicate, duplicate, distinct)])
                    )
                    rows = dataset.process(op).data.take_all()
                    self.assertEqual(len(rows), 2)
                    self.assertEqual({row["text"] for row in rows}, {duplicate, distinct})
                    self.assertTrue(all(set(row) == {"text"} for row in rows))
                finally:
                    ray.shutdown()

    @TEST_TAG("ray")
    def test_run_isolation_with_overlapping_uids_and_lazy_results(self):
        import ray

        from data_juicer.ops.deduplicator.ray_bts_minhash_cpp_deduplicator import (
            RayBTSMinhashCppDeduplicator,
        )

        started = not ray.is_initialized()
        if started:
            ray.init(ignore_reinit_error=True)
        try:
            first = [{"body": word, "payload": i} for i, word in enumerate(("a" * 16, "b" * 16, "c" * 16))]
            second = [{"body": word, "payload": i} for i, word in enumerate(("d" * 16, "e" * 16, "f" * 16))]
            source_a = ray.data.from_items([first[0], *first], override_num_blocks=1)
            source_b = ray.data.from_items([*second[:2], second[1], second[2]], override_num_blocks=1)

            with TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir:
                options = {
                    "work_dir": work_dir,
                    "text_key": "body",
                    "tokenization": "character",
                    "window_size": 3,
                    "num_permutations": 16,
                    "num_bands": 4,
                    "num_rows_per_band": 4,
                    "union_find_parallel_num": 2,
                }
                first_op = RayBTSMinhashCppDeduplicator(**options)
                second_op = RayBTSMinhashCppDeduplicator(**options)
                first_result = first_op.run(source_a)
                second_result = first_op.run(source_b)
                chained_result = second_op.run(second_result)

                self.assertCountEqual(chained_result.take_all(), second)
                self.assertCountEqual(first_result.take_all(), first)
                self.assertCountEqual(second_result.take_all(), second)
                tmp = Path(work_dir) / ".tmp" / ray.get_runtime_context().get_job_id()
                self.assertEqual(len(list(tmp.iterdir())), 3)
        finally:
            if started:
                ray.shutdown()


if __name__ == "__main__":
    if sys.argv[1:] == ["--native-wheel-smoke"]:
        RayBTSMinhashCppDeduplicatorTest()._check_installed_cpp_deduplication()
    else:
        unittest.main()
