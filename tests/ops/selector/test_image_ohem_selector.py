import io
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.selector.image_ohem_selector import ImageOHEMSelector
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ImageOHEMSelectorTest(DataJuicerTestCaseBase):
    @staticmethod
    def _dataset():
        return Dataset.from_list([{"id": i, "images": []} for i in range(5)])

    def test_select_top_ratio_and_attach_loss(self):
        calls = []

        def score_fn(model, samples, images, device, **kwargs):
            calls.append(len(samples))
            return [sample["id"] for sample in samples]

        result = ImageOHEMSelector(score_fn=score_fn, top_ratio=0.4, batch_size=2, device="cpu").process(
            self._dataset()
        )

        self.assertEqual(calls, [2, 2, 1])
        self.assertEqual([sample["id"] for sample in result], [4, 3])
        self.assertEqual(
            [sample["__dj__stats__"]["image_ohem_loss"] for sample in result],
            [4.0, 3.0],
        )

    def test_topk_limits_ratio(self):
        result = ImageOHEMSelector(
            score_fn=lambda model, samples, images, device: [sample["id"] for sample in samples],
            top_ratio=1.0,
            topk=2,
            device="cpu",
        ).process(self._dataset())
        self.assertEqual([sample["id"] for sample in result], [4, 3])

    def test_annotation_uses_effective_retention(self):
        dataset = Dataset.from_list([{"id": i, "images": []} for i in range(10)])
        cases = ((1.0, 5, 5, 5), (0.59, None, 5, 5), (0.6, 7, 6, 10), (None, 20, 10, 10))
        for ratio, topk, selected_rows, annotated_rows in cases:
            with self.subTest(ratio=ratio, topk=topk):
                selector = ImageOHEMSelector(
                    score_fn=lambda model, samples, images, device: [sample["id"] for sample in samples],
                    top_ratio=ratio,
                    topk=topk,
                    device="cpu",
                )
                with patch.object(Dataset, "map", autospec=True, side_effect=Dataset.map) as annotate:
                    result = selector.process(dataset)
                annotate.assert_called_once()
                self.assertEqual(len(annotate.call_args.args[0]), annotated_rows)
                expected_ids = list(range(9, 9 - selected_rows, -1))
                self.assertEqual(list(result["id"]), expected_ids)
                self.assertEqual([row["__dj__stats__"]["image_ohem_loss"] for row in result], expected_ids)

    def test_selected_losses_ties_and_existing_stats(self):
        rows = [{"id": i, "images": [], "__dj__stats__": {"quality": i, "hardness": -99.0}} for i in range(6)]
        scores = [-3.0, 8.0, 8.0, -1.0, 8.0, 0.0]
        # A preselected dataset has a different logical row order. Losses and
        # stable tie-breaking must follow that order, not backing Arrow indices.
        dataset = Dataset.from_list(rows).select([4, 0, 2, 5, 1, 3])
        original = dataset.to_list()
        for topk in (1, 3, 4, 20):
            with self.subTest(topk=topk):
                scored = []

                def score_fn(model, samples, images, device):
                    scored.extend(row["id"] for row in samples)
                    return [scores[row["id"]] for row in samples]

                result = ImageOHEMSelector(
                    score_fn=score_fn,
                    topk=topk,
                    batch_size=2,
                    loss_field="hardness",
                    device="cpu",
                ).process(dataset)
                expected = sorted(original, key=lambda row: scores[row["id"]], reverse=True)[:topk]
                expected = [
                    dict(
                        row,
                        __dj__stats__={
                            **row["__dj__stats__"],
                            "hardness": scores[row["id"]],
                        },
                    )
                    for row in expected
                ]
                self.assertEqual(result.to_list(), expected)
                self.assertEqual(scored, [row["id"] for row in original])
                self.assertEqual(dataset.to_list(), original)

    def test_nullable_stats_on_selected_and_discarded_rows(self):
        dataset = Dataset.from_dict({
            "id": [0, 3, 1, 2],
            "images": [[], [], [], []],
            "__dj__stats__": [None, {"quality": 0.8}, {"quality": 0.4}, None],
        })
        original = dataset.to_list()
        for topk in (2, 3):
            with self.subTest(topk=topk):
                result = ImageOHEMSelector(
                    score_fn=lambda model, samples, images, device: [sample["id"] / 2 for sample in samples],
                    topk=topk,
                    batch_size=2,
                    device="cpu",
                ).run(dataset)
                self.assertEqual(list(result["id"]), [3, 2, 1][:topk])
                self.assertEqual(list(result["__dj__stats__"]), [
                    {"quality": 0.8, "image_ohem_loss": 1.5},
                    {"quality": None, "image_ohem_loss": 1.0},
                    {"quality": 0.4, "image_ohem_loss": 0.5},
                ][:topk])
                self.assertEqual(dataset.to_list(), original)

    def test_stats_first_populated_after_initial_writer_batch(self):
        # The first 1000 rows written by Dataset.map have no quality values.
        dataset = Dataset.from_dict({
            "id": list(range(1001)),
            "__dj__stats__": [None] * 1000 + [{"quality": 0.75}],
        })
        result = ImageOHEMSelector(
            score_fn=lambda model, samples, images, device: [sample["id"] / 2 for sample in samples],
            topk=1001,
            batch_size=128,
            device="cpu",
        ).run(dataset)
        self.assertEqual(result[0]["__dj__stats__"], {"quality": 0.75, "image_ohem_loss": 500.0})
        self.assertEqual(result[-1]["__dj__stats__"], {"quality": None, "image_ohem_loss": 0.0})

    def test_load_functions_from_file(self):
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w+") as score_file:
            score_file.write(
                "def model_factory(offset=0):\n"
                "    return {'offset': offset}\n\n"
                "def score_fn(model, samples, images, device, multiplier=1):\n"
                "    return [(sample['id'] + model['offset']) * multiplier "
                "for sample in samples]\n"
            )
            score_file.flush()
            result = ImageOHEMSelector(
                score_file=score_file.name,
                model_kwargs={"offset": 1},
                score_kwargs={"multiplier": 2},
                topk=1,
                device="cpu",
            ).process(self._dataset())
        self.assertEqual(result[0]["id"], 4)
        self.assertEqual(result[0]["__dj__stats__"]["image_ohem_loss"], 10.0)

    def test_load_dataclass_from_file(self):
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w+") as score_file:
            score_file.write(
                "from __future__ import annotations\n"
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class ScoreConfig:\n"
                "    offset: float = 1.0\n\n"
                "def score_fn(model, samples, images, device):\n"
                "    config = ScoreConfig()\n"
                "    return [sample['id'] + config.offset for sample in samples]\n"
            )
            score_file.flush()
            selector = ImageOHEMSelector(score_file=score_file.name, topk=1, device="cpu")
            result = selector.process(self._dataset())

        self.assertIn(selector._module_name, sys.modules)
        self.assertEqual(result[0]["id"], 4)
        sys.modules.pop(selector._module_name, None)

    def test_score_modules_have_unique_names(self):
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w+") as score_file:
            score_file.write("def score_fn(model, samples, images, device):\n    return [0] * len(samples)\n")
            score_file.flush()
            first_selector = ImageOHEMSelector(score_file=score_file.name, topk=1)
            second_selector = ImageOHEMSelector(score_file=score_file.name, topk=1)

        self.assertNotEqual(first_selector._module_name, second_selector._module_name)
        sys.modules.pop(first_selector._module_name, None)
        sys.modules.pop(second_selector._module_name, None)

    def test_failed_module_is_removed(self):
        module_names_before = set(sys.modules)
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w+") as score_file:
            score_file.write("raise RuntimeError('module load failed')\n")
            score_file.flush()
            with self.assertRaisesRegex(RuntimeError, "module load failed"):
                ImageOHEMSelector(score_file=score_file.name, topk=1)

        new_module_names = set(sys.modules) - module_names_before
        self.assertFalse(any(name.startswith("data_juicer_image_ohem_") for name in new_module_names))

    def test_load_images_from_bytes_only(self):
        first_image = Image.new("RGB", (3, 2), color="red")
        first_image_buffer = io.BytesIO()
        first_image.save(first_image_buffer, format="PNG")
        selector = ImageOHEMSelector(score_fn=lambda *args: [], topk=1)
        images = selector._images(
            {
                "images": ["/path/does/not/exist.png"],
                "image_bytes": [first_image_buffer.getvalue()],
            }
        )
        self.assertEqual(images[0].size, (3, 2))

    def test_load_images_with_partial_bytes(self):
        first_image = Image.new("RGB", (3, 2), color="red")
        first_image_buffer = io.BytesIO()
        first_image.save(first_image_buffer, format="PNG")

        with tempfile.NamedTemporaryFile(suffix=".png") as second_image_file:
            Image.new("RGB", (5, 4), color="blue").save(second_image_file.name)
            selector = ImageOHEMSelector(score_fn=lambda *args: [], topk=1)
            images = selector._images(
                {
                    "images": ["/path/does/not/exist.png", second_image_file.name],
                    "image_bytes": [first_image_buffer.getvalue(), None],
                }
            )

        self.assertEqual([image.size for image in images], [(3, 2), (5, 4)])

    def test_release_model_after_success_and_error(self):
        class Model:
            def __init__(self):
                self.devices = []

            def to(self, device):
                self.devices.append(device)
                return self

            def eval(self):
                return self

        success_model = Model()
        success_selector = ImageOHEMSelector(
            model_factory=lambda: success_model,
            score_fn=lambda model, samples, images, device: [sample["id"] for sample in samples],
            topk=1,
            device="cuda",
        )
        success_selector.process(self._dataset())
        self.assertIsNone(success_selector._model)
        self.assertEqual(success_model.devices, ["cuda", "cpu"])

        failed_model = Model()

        def failed_score_fn(model, samples, images, device):
            raise RuntimeError("scoring failed")

        failed_selector = ImageOHEMSelector(
            model_factory=lambda: failed_model,
            score_fn=failed_score_fn,
            topk=1,
            device="cuda",
        )
        with self.assertRaisesRegex(RuntimeError, "scoring failed"):
            failed_selector.process(self._dataset())
        self.assertIsNone(failed_selector._model)
        self.assertEqual(failed_model.devices, ["cuda", "cpu"])

    def test_reject_wrong_number_of_losses(self):
        selector = ImageOHEMSelector(
            score_fn=lambda model, samples, images, device: [1.0],
            topk=1,
            batch_size=2,
            device="cpu",
        )
        with self.assertRaisesRegex(ValueError, "one loss per sample"):
            selector.process(self._dataset())

    def test_validate_parameters(self):
        with self.assertRaises(ValueError):
            ImageOHEMSelector(score_fn=lambda *args: [], top_ratio=1.1)
        with self.assertRaises(ValueError):
            ImageOHEMSelector(score_fn=lambda *args: [], topk=-1)
        with self.assertRaises(ValueError):
            ImageOHEMSelector(score_fn=lambda *args: [])


if __name__ == "__main__":
    unittest.main()
