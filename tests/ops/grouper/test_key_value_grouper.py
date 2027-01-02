import unittest
import weakref
from unittest.mock import Mock, patch

import pyarrow

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.grouper.key_value_grouper import KeyValueGrouper
from data_juicer.utils.unittest_utils import TEST_TAG, DataJuicerTestCaseBase


class KeyValueGrouperTest(DataJuicerTestCaseBase):

    def test_process_releases_rows_in_one_pass(self):
        class Row(dict):
            pass

        class Rows:
            used = False

            def __len__(self):
                return 4096

            def __iter__(self):
                if self.used:
                    raise AssertionError("Dataset read more than once")
                self.used = True
                refs = []
                for i in range(len(self)):
                    row = Row(group=i % 2, id=i)
                    refs.append(weakref.ref(row))
                    yield row
                # Count before the grouper can release any buffered rows on return.
                self.live_rows = sum(ref() is not None for ref in refs)

        rows = Rows()
        groups = KeyValueGrouper(["group"]).process(rows)
        self.assertEqual(groups, [{"group": [g] * 2048, "id": list(range(g, 4096, 2))} for g in (0, 1)])
        self.assertLessEqual(rows.live_rows, 2)

    def test_process_returns_empty_dataset_unchanged(self):
        op = KeyValueGrouper(["group"])
        dataset = Dataset.from_dict({"group": []})
        self.assertEqual(op.process(dataset).to_dict(), {"group": []})
        empty = ()
        self.assertIs(op.process(empty), empty)

    def test_process_preserves_order_for_literal_and_nested_keys(self):
        rows = [
            {"meta.lang": "z", "meta": {"lang": "a"}, "id": 0},
            {"meta": {"lang": "a"}, "id": 1},
            {"meta.lang": "z", "meta": {"lang": "b"}, "id": 2},
            {"meta": {"lang": "b"}, "id": 3},
            {"meta": {"lang": "a"}, "id": 4},
        ]
        groups = KeyValueGrouper(["meta.lang"]).process(rows)
        self.assertEqual([group["id"] for group in groups], [[0, 2], [1, 4], [3]])

    def test_process_uses_first_row_schema_per_group(self):
        op = KeyValueGrouper(["group"])
        # Tuples keep plain dict lookups. The nested-access wrapper converts lists of dicts.
        rows = ({"group": 0}, {"group": 1, "id": 1}, {"group": 0, "id": 2})
        self.assertEqual(op.process(rows), [{"group": [0, 0]}, {"group": [1], "id": [1]}])
        with self.assertRaisesRegex(KeyError, "id"):
            op.process(({"group": 1, "id": 1}, {"group": 1}))
        self.assertEqual(op.process(({}, {}, {"extra": 1})), [{}])

    def _run_helper(self, op, samples, target):
        dataset = Dataset.from_list(samples)
        new_dataset = op.run(dataset)

        for batched_sample in new_dataset:
            lang = batched_sample['meta'][0]['language']
            self.assertEqual(batched_sample['text'], target[lang])

    def test_key_value_grouper(self):

        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!",
                'meta': {
                    'language': 'en'
                }
            },
            {
                'text': "Welcome to Alibaba.",
                'meta': {
                    'language': 'en'
                }
            },
            {
                'text': '欢迎来到阿里巴巴！',
                'meta': {
                    'language': 'zh'
                }
            },
        ]
        tgt_list = {
            'en':[
                "Today is Sunday and it's a happy day!",
                "Welcome to Alibaba."
            ],
            'zh':[
                '欢迎来到阿里巴巴！'
            ]
        }

        op = KeyValueGrouper(['meta.language'])
        self._run_helper(op, ds_list, tgt_list)

    def test_key_value_grouper_numeric_key(self):
        # JSON object keys are strings, even numeric ones such as years
        ds_list = [
            {'text': 'a', 'meta': {'language': 'en', 'rank': {'2024': 'top'}}},
            {'text': 'b', 'meta': {'language': 'zh', 'rank': {'2024': 'low'}}},
            {'text': 'c', 'meta': {'language': 'en', 'rank': {'2024': 'top'}}},
        ]
        tgt_list = {'en': ['a', 'c'], 'zh': ['b']}

        op = KeyValueGrouper(['meta.rank.2024'])
        self._run_helper(op, ds_list, tgt_list)

    def test_key_value_grouper_dotted_column(self):
        # flattened exports keep "meta.language" as one top-level column
        ds_list = [
            {'text': 'a', 'meta.language': 'en'},
            {'text': 'b', 'meta.language': 'zh'},
            {'text': 'c', 'meta.language': 'en'},
        ]
        op = KeyValueGrouper(['meta.language'])
        new_dataset = op.run(Dataset.from_list(ds_list))

        groups = sorted((s['meta.language'], s['text']) for s in new_dataset)
        self.assertEqual(groups, [(['en', 'en'], ['a', 'c']), (['zh'], ['b'])])

    def test_literal_column_takes_precedence_over_nested_path(self):
        op = KeyValueGrouper(['meta.language'])
        for value in ('en', None):
            row = {'meta.language': value, 'meta': {'language': 'fr'}, 'language': 'zh'}
            sample = Dataset.from_list([row])[0]
            self.assertEqual(op._group_key(sample), op._group_key({'meta.language': value}))

    def test_ray_group_keys_dotted_column(self):
        op = KeyValueGrouper(['meta.language'])
        dataset = Mock()
        op.run_ray(dataset)
        add_group_keys = dataset.map_batches.call_args.args[0]

        batch = pyarrow.table({'text': ['a', 'b', 'c'], 'meta.language': ['en', 'zh', 'en']})
        keys = add_group_keys(batch)['group_key'].to_pylist()
        self.assertEqual(keys[0], keys[2])
        self.assertNotEqual(keys[0], keys[1])

    def _check_projection(self, batch, keys, columns):
        op = KeyValueGrouper(keys)
        dataset = Mock()
        op.run_ray(dataset)
        add_group_keys = dataset.map_batches.call_args.args[0]
        with patch.object(op, "_group_key", wraps=op._group_key) as group_key:
            result = add_group_keys(batch)

        self.assertEqual(group_key.call_count, len(batch))
        for call in group_key.call_args_list:
            self.assertEqual(set(call.args[0]), columns)

        expected_keys = pyarrow.array([op._group_key(row) for row in batch.to_pylist()], type=pyarrow.string())
        expected = pyarrow.Table.from_arrays([expected_keys, batch.to_struct_array()], names=["group_key", "sample"])
        self.assertTrue(result.equals(expected))

    def test_group_key_projection(self):
        batch = pyarrow.table(
            {
                "text": ["one", "two"],
                "meta": [{"language": "en", "rank": {"2024": rank}} for rank in ("top", "low")],
                "source": ["a", "b"],
                "group_key": ["keep 1", "keep 2"],
                "payload": [b"a" * 262144, b"b" * 262144],
            }
        )
        self._check_projection(batch, ["meta.language", "meta.rank.2024", "source"], {"meta", "source"})

    def test_group_key_projection_missing_columns(self):
        batch = pyarrow.table({"text": ["one", "two"], "payload": [b"a", b"b"]})
        self._check_projection(batch, ["missing.a", "absent"], set())

    def test_group_key_projection_special_columns(self):
        for keys, name, value in [
            (["meta.language", "missing_col"], "meta", {"language": "en"}),
            (["a.b"], "a.b", "literal"),
            (["0"], "0", "zero"),
        ]:
            with self.subTest(keys=keys):
                batch = pyarrow.table({name: [value], "payload": [b"data"]})
                self._check_projection(batch, keys, {name})

    def test_group_key_projection_empty_batch(self):
        batch = pyarrow.table({"text": ["one"], "payload": [b"data"]}).slice(0, 0)
        for key in ("text", "missing"):
            with self.subTest(key=key):
                self._check_projection(batch, [key], set())

    @TEST_TAG("ray")
    def test_ray_groups_match_standalone(self):
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset
        from data_juicer.ops.base_op import convert_dict_list_to_list_dict

        samples = [
            {
                "text": str(i),
                "meta": {"language": language, "rank": {"2024": rank}},
                "source": source,
                "group_key": f"keep {i}",
                "payload": bytes([i, 0, 255]),
            }
            for i, (language, rank, source) in enumerate(
                [("en", "top", "a"), (None, "low", "b"), ("en", "top", "a"), ("en", "low", "a"), ("en", "top", "b")]
            )
        ]
        table = pyarrow.Table.from_pylist(samples)
        ray_data = ray.data.from_arrow([table.slice(i, 1) for i in range(len(samples))])

        def normalize(groups):
            rows = [sorted(convert_dict_list_to_list_dict(group), key=lambda row: row["text"]) for group in groups]
            return sorted(rows, key=lambda group: group[0]["text"])

        for keys in (
            ["meta.language", "meta.rank.2024", "source"],
            ["meta.language", "missing.field"],
            ["missing.field"],
        ):
            with self.subTest(keys=keys):
                op = KeyValueGrouper(keys)
                expected = op.process(Dataset.from_list(samples))
                actual = RayDataset(ray_data, auto_op_parallelism=False).process(op).data.take_all()
                self.assertEqual(normalize(actual), normalize(expected))


if __name__ == "__main__":
    unittest.main()
