import os
import unittest
from unittest.mock import call, patch

import numpy as np

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.filter.image_size_filter import ImageSizeFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

GET_FILE_SIZE = "data_juicer.ops.filter.image_size_filter.get_file_size"


class ImageSizeFilterTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    img1_path = os.path.join(data_path, 'img1.png')
    img2_path = os.path.join(data_path, 'img2.jpg')
    img3_path = os.path.join(data_path, 'img3.jpg')

    def _run_image_size_filter(self, dataset: Dataset, target_list, op):
        if Fields.stats not in dataset.features:
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.compute_stats)
        dataset = dataset.filter(op.process)
        dataset = dataset.select_columns(column_names=[op.image_key])
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

    def test_min_max(self):

        ds_list = [
            {
                'images': [self.img1_path]  # 171KB
            },
            {
                'images': [self.img2_path]  # 189KB
            },
            {
                'images': [self.img3_path]  # 114KB
            }
        ]
        tgt_list = [{'images': [self.img1_path]}]
        dataset = Dataset.from_list(ds_list)
        op = ImageSizeFilter(min_size='120kb', max_size='180KB')
        self._run_image_size_filter(dataset, tgt_list, op)

    def test_min(self):

        ds_list = [
            {
                'images': [self.img1_path]  # 171KB
            },
            {
                'images': [self.img2_path]  # 189KB
            },
            {
                'images': [self.img3_path]  # 114KB
            }
        ]
        tgt_list = [{'images': [self.img1_path]}, {'images': [self.img2_path]}]
        dataset = Dataset.from_list(ds_list)
        op = ImageSizeFilter(min_size='120kib')
        self._run_image_size_filter(dataset, tgt_list, op)

    def test_max(self):

        ds_list = [
            {
                'images': [self.img1_path]  # 171KB
            },
            {
                'images': [self.img2_path]  # 189KB
            },
            {
                'images': [self.img3_path]  # 114KB
            }
        ]
        tgt_list = [{'images': [self.img1_path]}, {'images': [self.img3_path]}]
        dataset = Dataset.from_list(ds_list)
        op = ImageSizeFilter(max_size='180KiB')
        self._run_image_size_filter(dataset, tgt_list, op)

    def test_any(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img3_path]
        }, {
            'images': [self.img1_path, self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img1_path, self.img3_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageSizeFilter(min_size='120kb',
                             max_size='180KB',
                             any_or_all='any')
        self._run_image_size_filter(dataset, tgt_list, op)

    def test_all(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img3_path]
        }, {
            'images': [self.img1_path, self.img3_path]
        }]
        tgt_list = []
        dataset = Dataset.from_list(ds_list)
        op = ImageSizeFilter(min_size='120kb',
                             max_size='180KB',
                             any_or_all='all')
        self._run_image_size_filter(dataset, tgt_list, op)

    @patch(GET_FILE_SIZE)
    def test_nullable_image_bytes_batched_and_single(self, get_file_size):
        def disk_size(path):
            self.assertEqual(path, "disk")
            return 9

        get_file_size.side_effect = disk_size
        op = ImageSizeFilter()
        images = [["disk"], ["virtual", "disk"]]
        image_bytes = [None, [b"abc", None]]
        batch = {"images": images, "image_bytes": image_bytes, Fields.stats: [{}, {}]}
        stats = op.compute_stats(batch)[Fields.stats]
        sizes = [stat[StatsKeys.image_sizes] for stat in stats]
        self.assertEqual(sizes, [[9], [3, 9]])
        self.assertEqual(get_file_size.call_args_list, [call("disk"), call("disk")])

        get_file_size.reset_mock()
        single_sizes = []
        for paths, buffers in zip(images, image_bytes):
            row = {"images": paths, "image_bytes": buffers, Fields.stats: {}}
            single_sizes.append(op.compute_stats_single(row)[Fields.stats][StatsKeys.image_sizes])
        self.assertEqual(single_sizes, sizes)
        self.assertEqual(get_file_size.call_args_list, [call("disk"), call("disk")])

    @patch(GET_FILE_SIZE, return_value=9)
    def test_nullable_image_bytes_dataset(self, get_file_size):
        rows = [
            {"images": ["virtual", "disk"], "image_bytes": [b"abc", None]},
            {"images": ["disk"]},
            {"images": ["empty"], "image_bytes": [b""]},
        ]
        dataset = Dataset.from_list(rows).add_column(Fields.stats, [{}, {}, {}])
        self.assertIsNone(dataset[1]["image_bytes"])
        for strategy, expected in [("any", [["virtual", "disk"], ["disk"]]), ("all", [["disk"]])]:
            with self.subTest(strategy=strategy):
                get_file_size.reset_mock()
                op = ImageSizeFilter(min_size="5", any_or_all=strategy)
                computed = dataset.map(op.compute_stats)
                sizes = [row[Fields.stats][StatsKeys.image_sizes] for row in computed]
                self.assertEqual(sizes, [[3, 9], [9], [0]])
                self.assertEqual(list(computed.filter(op.process)["images"]), expected)
                self.assertEqual(get_file_size.call_args_list, [call("disk"), call("disk")])

    @patch(GET_FILE_SIZE)
    def test_zero_length_image_bytes(self, get_file_size):
        row = {"images": ["virtual"], "image_bytes": [b""], Fields.stats: {}}
        stats = ImageSizeFilter().compute_stats_single(row)[Fields.stats]
        self.assertEqual(stats[StatsKeys.image_sizes], [0])
        get_file_size.assert_not_called()

    @patch(GET_FILE_SIZE)
    def test_mismatched_image_bytes_length(self, get_file_size):
        op = ImageSizeFilter()
        for buffers in [[b"a"], [b"a", b"b", b"c"]]:
            with self.subTest(buffers=buffers):
                get_file_size.reset_mock()
                get_file_size.side_effect = [7, 9]
                row = {"images": ["first", "second"], "image_bytes": buffers, Fields.stats: {}}
                stats = op.compute_stats_single(row)[Fields.stats]
                self.assertEqual(stats[StatsKeys.image_sizes], [7, 9])
                self.assertEqual(get_file_size.call_args_list, [call("first"), call("second")])

    @patch(GET_FILE_SIZE)
    def test_cached_and_empty_image_sizes(self, get_file_size):
        op = ImageSizeFilter()
        cached = {"images": ["disk"], "image_bytes": None, Fields.stats: {StatsKeys.image_sizes: [42]}}
        self.assertEqual(op.compute_stats_single(cached)[Fields.stats][StatsKeys.image_sizes], [42])
        empty = {"images": [], "image_bytes": None, Fields.stats: {}}
        sizes = op.compute_stats_single(empty)[Fields.stats][StatsKeys.image_sizes]
        self.assertIsInstance(sizes, np.ndarray)
        self.assertEqual(sizes.size, 0)
        get_file_size.assert_not_called()


if __name__ == '__main__':
    unittest.main()
