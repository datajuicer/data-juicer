import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from data_juicer.ops.deduplicator.image_deduplicator import ImageDeduplicator
from data_juicer.ops.deduplicator.ray_basic_deduplicator import DedupSet
from data_juicer.ops.deduplicator.ray_image_deduplicator import RayImageDeduplicator
from data_juicer.utils.constant import Fields, HashKeys
from data_juicer.utils.unittest_utils import TEST_TAG, DataJuicerTestCaseBase


class RayImageDeduplicatorTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "data")
    img1_path = os.path.join(data_path, "img1.png")
    img2_path = os.path.join(data_path, "img2.jpg")
    img3_path = os.path.join(data_path, "img3.jpg")
    # img4.png is a duplicate sample of img1.png
    img4_path = os.path.join(data_path, "img4.png")
    if not os.path.exists(img4_path):
        os.symlink(img1_path, img4_path)
    # img5.jpg is a duplicate sample of img2.jpg
    img5_path = os.path.join(data_path, "img5.jpg")
    if not os.path.exists(img5_path):
        os.symlink(img2_path, img5_path)
    # img6.jpg is a duplicate sample of img3.jpg
    img6_path = os.path.join(data_path, "img6.jpg")
    if not os.path.exists(img6_path):
        os.symlink(img3_path, img6_path)
    # img7.jpg is a duplicate sample of img6.jpg
    img7_path = os.path.join(data_path, "img7.jpg")
    if not os.path.exists(img7_path):
        os.symlink(img6_path, img7_path)

    def _run_image_deduplicator(self, samples, target_list, **kwargs):
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        # Keep each fixture in one batch so we can assert which copy survives.
        op = RayImageDeduplicator(num_proc=1, auto_op_parallelism=False, **kwargs)
        dataset = RayDataset(ray.data.from_items(samples, override_num_blocks=1), auto_op_parallelism=False)
        dataset.process([op])
        rows = dataset.data.take_all()
        self.assertEqual([{key: row[key] for key in samples[0]} for row in rows], target_list)

    @TEST_TAG("ray")
    def test_order_and_repeated_slots(self):
        a, b = self.img1_path, self.img2_path
        sequences = [[a], [a, a], [a, b], [b, a], [a, b, a], [a, a, b]]
        samples = [{"images": paths} for paths in sequences]
        self._run_image_deduplicator(samples + [samples[2]], samples)

    @TEST_TAG("ray")
    def test_byte_hash_parity(self):
        a, b = Path(self.img1_path).read_bytes(), Path(self.img2_path).read_bytes()
        ray_op, standalone = RayImageDeduplicator(), ImageDeduplicator()
        hashes = []
        for data in ([a], [a, a], [a, b], [b, a], [a, b, a]):
            sample = {"images": ["placeholder"] * len(data), "image_bytes": data}
            digest = ray_op.calculate_hash(sample)
            self.assertEqual(digest, standalone.compute_hash(sample)[HashKeys.imagehash])
            hashes.append(digest)
        self.assertEqual(len(set(hashes)), len(hashes))

    @TEST_TAG("ray")
    def test_repeated_images_encoded_once(self):
        op = RayImageDeduplicator()
        with patch.object(op.hasher, "encode_image", wraps=op.hasher.encode_image) as encode:
            digest = op.calculate_hash({"images": [self.img1_path] * 2})
            encode.assert_called_once()
        self.assertEqual(digest, op.calculate_hash({"images": [self.img1_path]}) * 2)

    @TEST_TAG("ray")
    def test_image_lifetime(self):
        op = RayImageDeduplicator()
        sample = {"images": ["first", "second"], Fields.context: {}}
        for context, fail in [(False, False), (False, True), (True, False)]:
            with self.subTest(context=context, fail=fail):
                images = [Image.new("RGB", (8, 8)) for _ in range(2)]
                for image in images:
                    self.addCleanup(image.close)
                with patch("data_juicer.ops.deduplicator.ray_image_deduplicator.load_image", side_effect=images):
                    if fail:
                        with patch.object(op.hasher, "encode_image", side_effect=ValueError("encoding failed")):
                            with self.assertRaisesRegex(ValueError, "encoding failed"):
                                op.calculate_hash(sample)
                    else:
                        op.calculate_hash(sample, context=context)
                for image in images:
                    if context:
                        self.assertEqual(image.getpixel((0, 0)), (0, 0, 0))
                    else:
                        with self.assertRaises(ValueError):
                            image.getpixel((0, 0))

    @TEST_TAG("ray")
    def test_failed_image_does_not_claim_a_partial_hash(self):
        op = RayImageDeduplicator(skip_op_error=True)
        op.backend = Mock(wraps=DedupSet())
        a, b = self.img1_path, self.img2_path
        samples = {
            "id": [0, 1, 2, 3],
            "images": [[a, b], [a, b], [a], [a, b]],
            "image_bytes": [[], [None, b"broken"], [], []],
        }
        result = op.compute_stats(samples)
        self.assertEqual(result["id"], [0, 2, 3])
        self.assertEqual(op.process(result), [True, True, False])
        op.backend.is_unique_batch.assert_called_once()
        expected = [op.calculate_hash({"images": paths}) for paths in ([a, b], [a])]
        self.assertEqual(op.backend.is_unique_batch.call_args.args[0], expected)

    @TEST_TAG("ray")
    def test_missing_images_bypass_backend(self):
        op = RayImageDeduplicator()
        op.backend = Mock()
        batch = op.compute_stats({"images": [None, [], None]})
        self.assertEqual(op.process(batch), [True, True, True])
        self.assertTrue(op.process_single(op.compute_stats_single({})))
        op.backend.is_unique_batch.assert_not_called()
        op.backend.is_unique.assert_not_called()

    @TEST_TAG("ray")
    def test_1(self):

        ds_list = [{"images": [self.img1_path]}, {"images": [self.img2_path]}, {"images": [self.img3_path]}]
        tgt_list = [{"images": [self.img1_path]}, {"images": [self.img2_path]}, {"images": [self.img3_path]}]
        self._run_image_deduplicator(ds_list, tgt_list)

    @TEST_TAG("ray")
    def test_2(self):

        ds_list = [{"images": [self.img1_path]}, {"images": [self.img2_path]}, {"images": [self.img2_path]}]
        tgt_list = [{"images": [self.img1_path]}, {"images": [self.img2_path]}]
        self._run_image_deduplicator(ds_list, tgt_list)

    @TEST_TAG("ray")
    def test_3(self):

        ds_list = [
            {"images": [self.img1_path]},
            {"images": [self.img2_path]},
            {"images": [self.img3_path]},
            {"images": [self.img4_path]},
            {"images": [self.img5_path]},
            {"images": [self.img6_path]},
            {"images": [self.img7_path]},
        ]
        tgt_list = [{"images": [self.img1_path]}, {"images": [self.img2_path]}, {"images": [self.img3_path]}]
        self._run_image_deduplicator(ds_list, tgt_list)

    # @TEST_TAG("ray")
    # def test_3_consider_text(self):

    #     ds_list = [{
    #         'images': [self.img1_path],
    #         'text': '<video> text1'
    #     }, {
    #         'images': [self.img2_path],
    #         'text': '<video> text2'
    #     }, {
    #         'images': [self.img3_path],
    #         'text': '<video> text3'
    #     }, {
    #         'images': [self.img4_path],
    #         'text': '<video> text1'
    #     }, {
    #         'images': [self.img5_path],
    #         'text': '<video> text5'
    #     }, {
    #         'images': [self.img6_path],
    #         'text': '<video> text3'
    #     }, {
    #         'images': [self.img7_path],
    #         'text': '<video> text7'
    #     }]
    #     tgt_list = [{
    #         'images': [self.img1_path],
    #         'text': '<video> text1'
    #     }, {
    #         'images': [self.img2_path],
    #         'text': '<video> text2'
    #     }, {
    #         'images': [self.img3_path],
    #         'text': '<video> text3'
    #     }, {
    #         'images': [self.img5_path],
    #         'text': '<video> text5'
    #     }, {
    #         'images': [self.img7_path],
    #         'text': '<video> text7'
    #     }]
    #     dataset = self.generate_dataset(ds_list)
    #     op = RayImageDeduplicator(consider_text=True)
    #     self._run_image_deduplicator(dataset, tgt_list, op)

    @TEST_TAG("ray")
    def test_4(self):

        ds_list = [
            {"images": [self.img1_path, self.img2_path, self.img3_path]},
            {"images": [self.img4_path, self.img5_path, self.img6_path]},
            {"images": [self.img7_path]},
            {"images": [self.img6_path]},
        ]
        tgt_list = [{"images": [self.img1_path, self.img2_path, self.img3_path]}, {"images": [self.img7_path]}]
        self._run_image_deduplicator(ds_list, tgt_list)

    # @TEST_TAG("ray")
    # def test_4_consider_text(self):

    #     ds_list = [{
    #         'images': [self.img1_path, self.img2_path, self.img3_path],
    #         'text': '<image> text1 <image> text2 <image> text3',
    #     }, {
    #         'images': [self.img4_path, self.img5_path, self.img6_path],
    #         'text': '<image> text1 <image> text5 <image> text3',
    #     }, {
    #         'images': [self.img7_path],
    #         'text': '<image> text6',
    #     }, {
    #         'images': [self.img6_path],
    #         'text': '<image> text6',
    #     }]
    #     tgt_list = [{
    #         'images': [self.img1_path, self.img2_path, self.img3_path],
    #         'text': '<image> text1 <image> text2 <image> text3',
    #     }, {
    #         'images': [self.img4_path, self.img5_path, self.img6_path],
    #         'text': '<image> text1 <image> text5 <image> text3',
    #     }, {
    #         'images': [self.img7_path],
    #         'text': '<image> text6',
    #     }]
    #     dataset = self.generate_dataset(ds_list)
    #     op = RayImageDeduplicator(consider_text=True)
    #     self._run_image_deduplicator(dataset, tgt_list, op)

    @TEST_TAG("ray")
    def test_5(self):

        ds_list = [
            {"images": [self.img1_path, self.img2_path]},
            {"images": [self.img2_path, self.img1_path]},
            {"images": [self.img4_path, self.img5_path]},
            {"images": [self.img7_path, self.img7_path]},
            {"images": [self.img6_path, self.img6_path]},
        ]
        tgt_list = [
            {"images": [self.img1_path, self.img2_path]},
            {"images": [self.img2_path, self.img1_path]},
            {"images": [self.img7_path, self.img7_path]},
        ]
        self._run_image_deduplicator(ds_list, tgt_list)

    @TEST_TAG("ray")
    def test_6(self):

        ds_list = [
            {"images": [self.img1_path, self.img2_path]},
            {"images": [self.img2_path, self.img1_path]},
            {"images": [self.img4_path, self.img5_path]},
            {"images": [self.img7_path, self.img7_path]},
            {"images": [self.img6_path, self.img6_path]},
        ]
        tgt_list = [
            {"images": [self.img1_path, self.img2_path]},
            {"images": [self.img2_path, self.img1_path]},
            {"images": [self.img7_path, self.img7_path]},
        ]
        self._run_image_deduplicator(ds_list, tgt_list, method="dhash")

    @TEST_TAG("ray")
    def test_7(self):

        ds_list = [
            {"images": [self.img1_path, self.img2_path]},
            {"images": [self.img2_path, self.img1_path]},
            {"images": [self.img4_path, self.img5_path]},
            {"images": [self.img7_path, self.img7_path]},
            {"images": [self.img6_path, self.img6_path]},
        ]
        tgt_list = [
            {"images": [self.img1_path, self.img2_path]},
            {"images": [self.img2_path, self.img1_path]},
            {"images": [self.img7_path, self.img7_path]},
        ]
        self._run_image_deduplicator(ds_list, tgt_list, method="whash")

    @TEST_TAG("ray")
    def test_8(self):

        ds_list = [
            {"images": [self.img1_path, self.img2_path]},
            {"images": [self.img2_path, self.img1_path]},
            {"images": [self.img4_path, self.img5_path]},
            {"images": [self.img7_path, self.img7_path]},
            {"images": [self.img6_path, self.img6_path]},
        ]
        tgt_list = [
            {"images": [self.img1_path, self.img2_path]},
            {"images": [self.img2_path, self.img1_path]},
            {"images": [self.img7_path, self.img7_path]},
        ]
        self._run_image_deduplicator(ds_list, tgt_list, method="ahash")

    @TEST_TAG("ray")
    def test_no_image(self):

        ds_list = [
            {
                "images": [],
                "text": "text1",
            },
            {
                "images": [],
                "text": "text2",
            },
            {
                "images": [self.img7_path],
                "text": "<image> text6",
            },
            {
                "images": [self.img6_path],
                "text": "<image> text6",
            },
        ]
        tgt_list = [
            {
                "images": [],
                "text": "text1",
            },
            {
                "images": [],
                "text": "text2",
            },
            {
                "images": [self.img7_path],
                "text": "<image> text6",
            },
        ]
        self._run_image_deduplicator(ds_list, tgt_list)

    # @TEST_TAG("ray")
    # def test_no_image_consider_text(self):

    #     ds_list = [{
    #         'images': [],
    #         'text': 'text1',
    #     }, {
    #         'images': [],
    #         'text': 'text2',
    #     }, {
    #         'images': [],
    #         'text': 'text1',
    #     }, {
    #         'images': [],
    #         'text': 'text3',
    #     }, {
    #         'images': [self.img7_path],
    #         'text': '<image> text6',
    #     }, {
    #         'images': [self.img6_path],
    #         'text': '<image> text6',
    #     }]
    #     tgt_list = [{
    #         'images': [],
    #         'text': 'text1',
    #     }, {
    #         'images': [],
    #         'text': 'text2',
    #     }, {
    #         'images': [],
    #         'text': 'text3',
    #     }, {
    #         'images': [self.img7_path],
    #         'text': '<image> text6',
    #     }]
    #     dataset = self.generate_dataset(ds_list)
    #     op = RayImageDeduplicator(consider_text=True)
    #     self._run_image_deduplicator(dataset, tgt_list, op)


if __name__ == "__main__":
    unittest.main()
