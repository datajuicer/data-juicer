import os
import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.deduplicator.image_deduplicator import ImageDeduplicator
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from data_juicer.utils.constant import Fields
from data_juicer.utils.constant import HashKeys


class ImageDeduplicatorTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    img1_path = os.path.join(data_path, 'img1.png')
    img2_path = os.path.join(data_path, 'img2.jpg')
    img3_path = os.path.join(data_path, 'img3.jpg')
    # img4.png is a duplicate sample of img1.png
    img4_path = os.path.join(data_path, 'img4.png')
    if not os.path.exists(img4_path):
        os.symlink(img1_path, img4_path)
    # img5.jpg is a duplicate sample of img2.jpg
    img5_path = os.path.join(data_path, 'img5.jpg')
    if not os.path.exists(img5_path):
        os.symlink(img2_path, img5_path)
    # img6.jpg is a duplicate sample of img3.jpg
    img6_path = os.path.join(data_path, 'img6.jpg')
    if not os.path.exists(img6_path):
        os.symlink(img3_path, img6_path)
    # img7.jpg is a duplicate sample of img6.jpg
    img7_path = os.path.join(data_path, 'img7.jpg')
    if not os.path.exists(img7_path):
        os.symlink(img6_path, img7_path)

    def _run_image_deduplicator(self, dataset: Dataset, target_list, op, show_num: int = 0):
        expected_keys = [op.image_key, op.text_key]
        key_list = [key for key in expected_keys
                    if len(target_list) > 0 and key in target_list[0]]

        dataset = dataset.map(op.compute_hash)
        dataset, dup_pairs = op.process(dataset, show_num=show_num)
        dataset = dataset.select_columns(column_names=key_list)
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)
        return dup_pairs

    def test_0(self):

        ds_list = [{
            'images': [self.img1_path]
        }]
        tgt_list = [{'images': [self.img1_path]}]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator()
        dup_pairs = self._run_image_deduplicator(dataset, tgt_list, op)
        self.assertEqual(len(dup_pairs), 0)

    def test_1(self):

        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator()
        self._run_image_deduplicator(dataset, tgt_list, op)
    
    def test_1_show_num(self):

        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator()
        dup_pairs = self._run_image_deduplicator(dataset, tgt_list, op, show_num=1)
        self.assertEqual(len(dup_pairs), 0)

    def test_2(self):

        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img2_path]
        }]
        tgt_list = [{'images': [self.img1_path]}, {'images': [self.img2_path]}]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator()
        self._run_image_deduplicator(dataset, tgt_list, op)
    
    def test_2_show_num(self):
        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img2_path]
        }]
        tgt_list = [{'images': [self.img1_path]}, {'images': [self.img2_path]}]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator()
        dup_pairs = self._run_image_deduplicator(dataset, tgt_list, op, show_num=1)
        self.assertEqual(len(dup_pairs), 1)

    def test_3(self):

        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }, {
            'images': [self.img4_path]
        }, {
            'images': [self.img5_path]
        }, {
            'images': [self.img6_path]
        }, {
            'images': [self.img7_path]
        }]
        tgt_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator()
        self._run_image_deduplicator(dataset, tgt_list, op)

    def test_3_consider_text(self):

        ds_list = [{
            'images': [self.img1_path],
            'text': '<video> text1'
        }, {
            'images': [self.img2_path],
            'text': '<video> text2'
        }, {
            'images': [self.img3_path],
            'text': '<video> text3'
        }, {
            'images': [self.img4_path],
            'text': '<video> text1'
        }, {
            'images': [self.img5_path],
            'text': '<video> text5'
        }, {
            'images': [self.img6_path],
            'text': '<video> text3'
        }, {
            'images': [self.img7_path],
            'text': '<video> text7'
        }]
        tgt_list = [{
            'images': [self.img1_path],
            'text': '<video> text1'
        }, {
            'images': [self.img2_path],
            'text': '<video> text2'
        }, {
            'images': [self.img3_path],
            'text': '<video> text3'
        }, {
            'images': [self.img5_path],
            'text': '<video> text5'
        }, {
            'images': [self.img7_path],
            'text': '<video> text7'
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator(consider_text=True)
        self._run_image_deduplicator(dataset, tgt_list, op)
    
    def test_3_consider_text_show_num(self):

        ds_list = [{
            'images': [self.img1_path],
            'text': '<video> text1'
        }, {
            'images': [self.img2_path],
            'text': '<video> text2'
        }, {
            'images': [self.img3_path],
            'text': '<video> text3'
        }, {
            'images': [self.img4_path],
            'text': '<video> text1'
        }, {
            'images': [self.img5_path],
            'text': '<video> text5'
        }, {
            'images': [self.img6_path],
            'text': '<video> text3'
        }, {
            'images': [self.img7_path],
            'text': '<video> text7'
        }]
        tgt_list = [{
            'images': [self.img1_path],
            'text': '<video> text1'
        }, {
            'images': [self.img2_path],
            'text': '<video> text2'
        }, {
            'images': [self.img3_path],
            'text': '<video> text3'
        }, {
            'images': [self.img5_path],
            'text': '<video> text5'
        }, {
            'images': [self.img7_path],
            'text': '<video> text7'
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator(consider_text=True)
        dup_pairs = self._run_image_deduplicator(dataset, tgt_list, op, show_num=2)
        self.assertEqual(len(dup_pairs), 2)

    def test_4(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path, self.img3_path]
        }, {
            'images': [self.img4_path, self.img5_path, self.img6_path]
        }, {
            'images': [self.img7_path]
        }, {
            'images': [self.img6_path]
        }]
        tgt_list = [{
            'images': [self.img1_path, self.img2_path, self.img3_path]
        }, {
            'images': [self.img7_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator()
        self._run_image_deduplicator(dataset, tgt_list, op)

    def test_4_consider_text(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path, self.img3_path],
            'text': '<image> text1 <image> text2 <image> text3',
        }, {
            'images': [self.img4_path, self.img5_path, self.img6_path],
            'text': '<image> text1 <image> text5 <image> text3',
        }, {
            'images': [self.img7_path],
            'text': '<image> text6',
        }, {
            'images': [self.img6_path],
            'text': '<image> text6',
        }]
        tgt_list = [{
            'images': [self.img1_path, self.img2_path, self.img3_path],
            'text': '<image> text1 <image> text2 <image> text3',
        }, {
            'images': [self.img4_path, self.img5_path, self.img6_path],
            'text': '<image> text1 <image> text5 <image> text3',
        }, {
            'images': [self.img7_path],
            'text': '<image> text6',
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator(consider_text=True)
        self._run_image_deduplicator(dataset, tgt_list, op)

    def test_5(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img1_path]
        }, {
            'images': [self.img4_path, self.img5_path]
        }, {
            'images': [self.img7_path, self.img7_path]
        }, {
            'images': [self.img6_path, self.img6_path]
        }]
        tgt_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img1_path]
        }, {
            'images': [self.img7_path, self.img7_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator()
        self._run_image_deduplicator(dataset, tgt_list, op)

    def test_6(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img1_path]
        }, {
            'images': [self.img4_path, self.img5_path]
        }, {
            'images': [self.img7_path, self.img7_path]
        }, {
            'images': [self.img6_path, self.img6_path]
        }]
        tgt_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img1_path]
        }, {
            'images': [self.img7_path, self.img7_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator(method='dhash')
        self._run_image_deduplicator(dataset, tgt_list, op)

    def test_7(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img1_path]
        }, {
            'images': [self.img4_path, self.img5_path]
        }, {
            'images': [self.img7_path, self.img7_path]
        }, {
            'images': [self.img6_path, self.img6_path]
        }]
        tgt_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img1_path]
        }, {
            'images': [self.img7_path, self.img7_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator(method='whash')
        self._run_image_deduplicator(dataset, tgt_list, op)

    def test_8(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img1_path]
        }, {
            'images': [self.img4_path, self.img5_path]
        }, {
            'images': [self.img7_path, self.img7_path]
        }, {
            'images': [self.img6_path, self.img6_path]
        }]
        tgt_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img1_path]
        }, {
            'images': [self.img7_path, self.img7_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator(method='ahash')
        self._run_image_deduplicator(dataset, tgt_list, op)

    def test_no_image(self):

        ds_list = [{
            'images': [],
            'text': 'text1',
        }, {
            'images': [],
            'text': 'text2',
        }, {
            'images': [self.img7_path],
            'text': '<image> text6',
        }, {
            'images': [self.img6_path],
            'text': '<image> text6',
        }]
        tgt_list = [{
            'images': [],
            'text': 'text1',
        }, {
            'images': [],
            'text': 'text2',
        }, {
            'images': [self.img7_path],
            'text': '<image> text6',
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator()
        self._run_image_deduplicator(dataset, tgt_list, op)

    def test_no_image_consider_text(self):

        ds_list = [{
            'images': [],
            'text': 'text1',
        }, {
            'images': [],
            'text': 'text2',
        }, {
            'images': [],
            'text': 'text1',
        }, {
            'images': [],
            'text': 'text3',
        }, {
            'images': [self.img7_path],
            'text': '<image> text6',
        }, {
            'images': [self.img6_path],
            'text': '<image> text6',
        }]
        tgt_list = [{
            'images': [],
            'text': 'text1',
        }, {
            'images': [],
            'text': 'text2',
        }, {
            'images': [],
            'text': 'text3',
        }, {
            'images': [self.img7_path],
            'text': '<image> text6',
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageDeduplicator(consider_text=True)
        self._run_image_deduplicator(dataset, tgt_list, op)
    
    def test_error_hash_method(self):
        with self.assertRaises(ValueError):
            op = ImageDeduplicator(method='error')

    def test_order_and_repeated_slots(self):
        a, b = self.img1_path, self.img2_path
        sequences = [[a], [a, a], [a, b], [b, a], [a, b, a], [a, a, b]]
        samples = [{"images": paths} for paths in sequences]
        dataset = Dataset.from_list(samples + [samples[2]])
        self._run_image_deduplicator(dataset, samples, ImageDeduplicator())

    def test_bytes_with_repeated_placeholders(self):
        a, b = Path(self.img1_path).read_bytes(), Path(self.img2_path).read_bytes()
        samples = [{"images": ["placeholder"] * 2, "image_bytes": data} for data in ([a, b], [a, a], [b, a])]
        op = ImageDeduplicator()
        dataset = Dataset.from_list(samples + [samples[0]]).map(op.compute_hash)
        kept, _ = op.process(dataset)
        self.assertEqual(kept["image_bytes"][:], [[a, b], [a, a], [b, a]])

    def test_image_hash_and_context(self):
        op = ImageDeduplicator()
        image = Image.new("RGB", (8, 8))
        self.addCleanup(image.close)
        expected = op.hasher.encode_image(image_array=np.array(image))
        sample = {"images": ["a", "a"], Fields.context: {}}
        with patch("data_juicer.ops.deduplicator.image_deduplicator.load_image", return_value=image) as load:
            with patch.object(op.hasher, "encode_image", wraps=op.hasher.encode_image) as encode:
                result = op.compute_hash(sample, context=True)
                load.assert_called_once_with("a")
                encode.assert_called_once()
        self.assertEqual(result[HashKeys.imagehash], expected * 2)
        self.assertEqual(result[Fields.context]["a"].getpixel((0, 0)), (0, 0, 0))

    def test_hash_matches_full_resolution_input(self):
        with Image.open(self.img2_path) as image:
            large = np.array(image)
        small = large[:5, :7].copy()
        for method in ("phash", "dhash", "ahash", "whash"):
            with self.subTest(method=method):
                op = ImageDeduplicator(method=method)
                expected = "".join(op.hasher.encode_image(image_array=pixels) for pixels in (large, small))
                images = [Image.fromarray(large), Image.fromarray(small)]
                with patch("data_juicer.ops.deduplicator.image_deduplicator.load_image", side_effect=images):
                    result = op.compute_hash({"images": ["large", "small"]})
                self.assertEqual(result[HashKeys.imagehash], expected)

    def test_release_image_before_loading_next_source(self):
        op = ImageDeduplicator()
        opened = []

        def load(source):
            if opened:
                with self.assertRaises(ValueError):
                    opened[-1].getpixel((0, 0))
            image = Image.new("RGB", (8, 8))
            self.addCleanup(image.close)
            opened.append(image)
            return image

        sample = {"images": ["a", "a", "a", "a"], "image_bytes": [b"x", None, b"y", b"x"]}
        with patch("data_juicer.ops.deduplicator.image_deduplicator.load_image", side_effect=load) as loader:
            with patch.object(op.hasher, "encode_image", side_effect=["x" * 16, "a" * 16, "y" * 16]) as encode:
                result = op.compute_hash(sample)
        self.assertEqual([call.args[0] for call in loader.call_args_list], [b"x", "a", b"y"])
        self.assertEqual(encode.call_count, 3)
        self.assertEqual(result[HashKeys.imagehash], "x" * 16 + "a" * 16 + "y" * 16 + "x" * 16)
        with self.assertRaises(ValueError):
            opened[-1].getpixel((0, 0))

    def test_load_error_takes_precedence_over_encoding_error(self):
        op = ImageDeduplicator()
        image = Image.new("RGB", (8, 8))
        self.addCleanup(image.close)
        with patch(
            "data_juicer.ops.deduplicator.image_deduplicator.load_image", side_effect=[image, OSError("missing")]
        ):
            with patch.object(op.hasher, "encode_image", side_effect=ValueError("corrupt")):
                with self.assertRaisesRegex(OSError, "missing"):
                    op.compute_hash({"images": ["a", "b"]})
        with self.assertRaises(ValueError):
            image.getpixel((0, 0))

    def test_image_cleanup(self):
        op = ImageDeduplicator()
        for failure in (None, "load", "encode"):
            with self.subTest(failure=failure):
                image = Image.new("RGB", (8, 8))
                self.addCleanup(image.close)
                sample = {"images": ["a"]}
                with patch(
                    "data_juicer.ops.deduplicator.image_deduplicator.load_image", side_effect=[image, OSError()]
                ):
                    if failure == "load":
                        sample["images"].append("b")
                        with self.assertRaises(OSError):
                            op.compute_hash(sample)
                    elif failure == "encode":
                        with patch.object(op.hasher, "encode_image", side_effect=ValueError("corrupt")):
                            with self.assertRaisesRegex(ValueError, "corrupt"):
                                op.compute_hash(sample)
                    else:
                        self.assertEqual(len(op.compute_hash(sample)[HashKeys.imagehash]), 16)
                with self.assertRaises(ValueError):
                    image.getpixel((0, 0))
            


if __name__ == '__main__':
    unittest.main()
