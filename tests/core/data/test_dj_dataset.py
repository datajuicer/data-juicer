import unittest
from datasets import Dataset, DatasetDict
from datasets.formatting.formatting import LazyBatch
from data_juicer.core.data import NestedDataset, wrap_func_with_nested_access
from data_juicer.core.data.dj_dataset import nested_obj_factory, NestedDatasetDict, NestedQueryDict
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TestNestedDataset(DataJuicerTestCaseBase):
    def setUp(self):
        """Set up test data"""
        super().setUp()

        self.data = [
            {
                'text': 'Hello',
                'score': 1,
                'metadata': {'lang': 'en'},
                'labels': [1, 2, 3]
            },
            {
                'text': 'World',
                'score': 2,
                'metadata': {'lang': 'es'},
                'labels': [4, 5, 6]
            },
            {
                'text': 'Test',
                'score': 3,
                'metadata': {'lang': 'fr'},
                'labels': [7, 8, 9]
            }
        ]
        self.dataset = NestedDataset(Dataset.from_list(self.data))

    def test_single_process_does_not_request_a_worker_pool(self):
        for count, ranked, expected in [(1, False, None), (2, False, 2), (1, True, 1)]:
            _, options = self.dataset.update_args([], {"num_proc": count, "with_rank": ranked})
            self.assertEqual(options["num_proc"], expected)

    def test_from_list_keeps_late_columns_in_first_seen_order(self):
        rows = [
            {"text": "first"},
            {"text": "second", "score": 0, "meta": {"lang": "zh"}},
            {"text": "third", "labels": [], "score": 2},
        ]

        dataset = NestedDataset.from_list(mapping=rows, split="train")

        self.assertIsInstance(dataset, NestedDataset)
        self.assertEqual(dataset.split, "train")
        self.assertEqual(dataset.column_names, ["text", "score", "meta", "labels"])
        self.assertEqual(dataset.to_list(), [
            {"text": "first", "score": None, "meta": None, "labels": None},
            {"text": "second", "score": 0, "meta": {"lang": "zh"}, "labels": None},
            {"text": "third", "score": 2, "meta": None, "labels": []},
        ])
        self.assertEqual(rows[0], {"text": "first"})

    def test_from_list_empty_first_row_preserves_alignment(self):
        dataset = NestedDataset.from_list([{}, {"id": 2**53 + 1}, {}, {"id": 0}])
        self.assertEqual(len(dataset), 4)
        self.assertEqual(list(dataset["id"]), [None, 2**53 + 1, None, 0])

    def test_from_list_consumes_one_shot_rows_once(self):
        rows = iter([{"item": "A"}, {"item": "B", "score": 0}])
        self.assertEqual(
            NestedDataset.from_list(rows).to_list(),
            [{"item": "A", "score": None}, {"item": "B", "score": 0}],
        )

    def test_from_list_missing_dotted_value_does_not_read_the_suffix(self):
        rows = [
            {"id": "unscored", "score": 0.98},
            {"id": "judged", "score": 0.1, "judge.score": 0.75},
            {"id": "empty", "score": 0.6, "judge.score": None},
        ]
        dataset = NestedDataset.from_list(rows)
        self.assertEqual(list(dataset["judge.score"]), [None, 0.75, None])
        scores = [dataset[i]["judge.score"] for i in range(len(dataset))]
        self.assertEqual(scores, [None, 0.75, None])
        selected = [i for i, score in enumerate(scores) if score is not None and score >= 0.5]
        self.assertEqual(list(dataset.select(selected)["id"]), ["judged"])
        nested = NestedDataset.from_list([{"judge": {"score": 0.2}, "score": 0.98}])
        self.assertEqual(nested[0]["judge.score"], 0.2)
        collision = NestedDataset.from_list([
            {"judge": {"score": 0.4}, "score": 0.98},
            {"judge": {"score": 0.5}, "judge.score": 0.8},
        ])
        self.assertIsNone(collision[0]["judge.score"])
        self.assertEqual(collision[0]["judge"]["score"], 0.4)
        self.assertEqual(list(collision["judge.score"]), [None, 0.8])

    def test_from_list_dense_rows_and_explicit_types(self):
        from datasets import Features, Value

        features = Features({"score": Value("int32")})
        rows = [{"score": 0}, {"score": 2}]
        dataset = NestedDataset.from_list(rows, features)
        self.assertEqual(dataset.features, features)
        self.assertEqual(dataset.to_list(), rows)
        self.assertEqual(NestedDataset.from_list(self.data).to_list(), self.data)
        self.assertEqual(NestedDataset.from_list([]).to_list(), [])

    def test_from_list_mix_fresh_and_cached_samples(self):
        from data_juicer.ops.filter.specified_numeric_field_filter import SpecifiedNumericFieldFilter
        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.utils.constant import Fields, StatsKeys

        fresh = {"text": "fresh", "score": 0.8}
        second = {"text": "cached", "score": 0.9}
        for cls, options, key, expected in [
            (SpecifiedNumericFieldFilter, {"field_key": "score", "min_value": 0.5}, "score", [0.8, 0.9]),
            (TextLengthFilter, {"min_len": 4}, StatsKeys.text_len, [5, 6]),
        ]:
            cached = cls(num_proc=1, **options).run(NestedDataset.from_list([second]))[0]
            for skip in (False, True):
                with self.subTest(op=cls.__name__, skip=skip):
                    dataset = NestedDataset.from_list([fresh, cached])
                    op = cls(num_proc=1, skip_op_error=skip, **options)
                    result = op.run(dataset)
                    self.assertEqual(list(result["text"]), ["fresh", "cached"])
                    self.assertEqual([s[key] for s in result[Fields.stats]], expected)
                    self.assertEqual(dataset[1][Fields.stats], cached[Fields.stats])
        self.assertNotIn(Fields.stats, fresh)

    def test_from_list_preserves_sparse_stats_across_batches(self):
        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.utils.constant import Fields, StatsKeys

        rows = [
            {"text": "cached", Fields.stats: {StatsKeys.text_len: 6, "rank": 0}},
            {"text": "fresh"},
            {"text": "x", Fields.stats: None},
            {"text": "partial", Fields.stats: {"other": False}},
            {"text": "last", Fields.stats: {}},
        ]
        for ordered in (rows, rows[::-1]):
            with self.subTest(first=ordered[0]["text"]):
                dataset = NestedDataset.from_list(iter(ordered))
                result = TextLengthFilter(min_len=4, num_proc=1, batch_size=2).run(dataset)
                kept = [r for r in ordered if r["text"] != "x"]
                self.assertEqual(list(result["text"]), [r["text"] for r in kept])
                self.assertEqual(
                    list(result[Fields.stats]),
                    [{**(r.get(Fields.stats) or {}), StatsKeys.text_len: len(r["text"])} for r in kept],
                )

    def test_from_list_missing_stats_are_not_cached_nulls(self):
        from data_juicer.ops.filter.specified_numeric_field_filter import SpecifiedNumericFieldFilter
        from data_juicer.utils.constant import Fields

        op = SpecifiedNumericFieldFilter(field_key="score", min_value=0.5, num_proc=1)
        for absent in ({}, {Fields.stats: None}):
            with self.subTest(absent=absent):
                rows = [
                    {"score": 0.8, **absent},
                    {"score": 0.9, Fields.stats: {"score": None, "rank": 0}},
                    {"score": 0.1, Fields.stats: {"score": 0.1}},
                ]
                result = op.run(NestedDataset.from_list(rows))
                self.assertEqual(list(result["score"]), [0.8, 0.9])
                self.assertEqual(list(result[Fields.stats]), [{"score": 0.8}, {"score": 0.9, "rank": 0}])
                self.assertIsNone(rows[1][Fields.stats]["score"])

    def test_from_list_mixed_stats_keep_numeric_boundaries(self):
        from data_juicer.ops.filter.specified_numeric_field_filter import SpecifiedNumericFieldFilter
        from data_juicer.utils.constant import Fields

        def numeric(low, high, skip=False):
            return SpecifiedNumericFieldFilter(
                field_key="score", min_value=low, max_value=high, num_proc=1, skip_op_error=skip
            )

        for value, low, high, expected in [
            (0.7, 0.0, 0.7, [1]),
            (0.500000000001, 0.500000000001, 0.8, [1]),
            (0.499999999999, 0.5, 0.8, []),
        ]:
            seed = NestedDataset.from_list([{"id": 1, "score": value, Fields.stats: {}}])
            cached = numeric(0, 1).run(seed)[0]
            fresh = {"id": 2, "score": 0.9}
            for rows in ([cached, fresh], [fresh, cached]):
                with self.subTest(value=value, first=rows[0]["id"]):
                    dataset = NestedDataset.from_list(rows)
                    selected = dataset.select([rows.index(cached)])
                    self.assertEqual(list(numeric(low, high).run(selected)["id"]), expected)
                    self.assertEqual(list(numeric(low, high, skip=True).run(dataset)["id"]), expected)
                    self.assertEqual(list(numeric(low, high).run(dataset)["id"]), expected)
                    self.assertEqual(selected[0][Fields.stats], {"score": value})
                    self.assertEqual(dataset.features[Fields.stats], Dataset.from_list([cached]).features[Fields.stats])

    def test_from_list_sparse_stats_preserve_typed_siblings_and_missing_scores(self):
        from data_juicer.ops.filter.specified_numeric_field_filter import SpecifiedNumericFieldFilter
        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.utils.constant import Fields, StatsKeys

        stats = {"rank": 2**53 + 1, "flags": [False, True], StatsKeys.text_len: 5}
        rows = [{"id": 1, "text": "first"}, {"id": 2, "text": "x", "score": 0.7, Fields.stats: stats}]
        dataset = NestedDataset.from_list(rows)
        self.assertEqual(list(dataset[Fields.stats]), [{}, stats])
        self.assertEqual(next(dataset.iter(batch_size=2))[Fields.stats], [{}, stats])

        # A cache hit keeps the short second text. The missing score on the first row still fails the numeric filter.
        lengths = TextLengthFilter(min_len=4, batch_size=1, num_proc=1).run(dataset)
        self.assertEqual(list(lengths["id"]), [1, 2])
        result = SpecifiedNumericFieldFilter(field_key="score", max_value=0.7, num_proc=1).run(lengths)
        self.assertEqual(list(result["id"]), [2])
        self.assertEqual(result[0][Fields.stats], {**stats, "score": 0.7})
        self.assertNotIn("score", stats)

    def test_from_list_integer_cache_and_fresh_float_score(self):
        from data_juicer.ops.filter.specified_numeric_field_filter import SpecifiedNumericFieldFilter
        from data_juicer.utils.constant import Fields

        rows = [{"score": 1, Fields.stats: {"score": 1}}, {"score": 0.7}]
        dataset = NestedDataset.from_list(rows)
        self.assertEqual(dataset.features, Dataset.from_list(rows).features)
        self.assertEqual(dataset.to_list(), Dataset.from_list(rows).to_list())
        result = SpecifiedNumericFieldFilter(field_key="score", max_value=0.7, num_proc=1).run(dataset)
        self.assertEqual(list(result["score"]), [0.7])
        self.assertEqual(list(result[Fields.stats]), [{"score": 0.7}])

    def test_from_list_mixed_sibling_does_not_reencode_typed_score(self):
        from data_juicer.ops.filter.specified_numeric_field_filter import SpecifiedNumericFieldFilter
        from data_juicer.utils.constant import Fields

        rows = [
            {"id": 1, "score": 0.7, Fields.stats: {"score": 0.7, "tag": True}},
            {"id": 2, "score": 0.9},
            {"id": 3, "score": 0.5, Fields.stats: {"score": 0.5, "tag": 2}},
        ]
        dataset = NestedDataset.from_list(rows, on_mixed_types="use_json")
        self.assertEqual(dataset.features, Dataset.from_list(rows, on_mixed_types="use_json").features)
        result = SpecifiedNumericFieldFilter(field_key="score", max_value=0.7, num_proc=1).run(dataset)
        self.assertEqual(list(result["id"]), [1, 3])
        self.assertEqual(result[0][Fields.stats]["score"], 0.7)

    def test_from_list_keeps_dense_stats_and_explicit_schema(self):
        from datasets import DatasetInfo, Features, Value
        from data_juicer.ops.filter.specified_numeric_field_filter import SpecifiedNumericFieldFilter
        from data_juicer.utils.constant import Fields

        rows = [
            {"text": "a", Fields.stats: {"score": 0.499999999999}},
            {"text": "b", Fields.stats: {"score": 0.500000000001}},
        ]
        dataset = NestedDataset.from_list(rows)
        self.assertEqual(dataset.to_list(), rows)
        self.assertEqual(dataset.features, Dataset.from_list(rows).features)

        # An empty object is still an explicitly supplied stats mapping. Keep
        # Arrow's typed struct even when some of its children are sparse.
        sparse = [
            {"score": 0.499999999999, Fields.stats: {"aux": 0.499999999999}},
            {"score": 0.500000000001, Fields.stats: {}},
        ]
        original = NestedDataset.from_list(sparse)
        self.assertEqual(original.to_list(), Dataset.from_list(sparse).to_list())
        op = SpecifiedNumericFieldFilter(field_key="score", min_value=0.5, num_proc=1)
        self.assertEqual(list(op.run(original)["score"]), [0.500000000001])

        features = Features({"text": Value("string"), Fields.stats: {"score": Value("float64")}})
        rows[1].pop(Fields.stats)
        for kwargs in ({"features": features}, {"info": DatasetInfo(features=features)}):
            typed = NestedDataset.from_list(rows, **kwargs)
            self.assertEqual(typed.features, features)
            self.assertEqual(typed.to_list(), Dataset.from_list(rows, features=features).to_list())

    def test_get_column_basic(self):
        """Test basic column retrieval"""
        # Test string column
        texts = self.dataset.get_column('text')
        self.assertEqual(texts, ['Hello', 'World', 'Test'])
        
        # Test numeric column
        scores = self.dataset.get_column('score')
        self.assertEqual(scores, [1, 2, 3])
        
        # Test dict column
        metadata = self.dataset.get_column('metadata')
        self.assertEqual(metadata, [
            {'lang': 'en'},
            {'lang': 'es'},
            {'lang': 'fr'}
        ])
        
        # Test list column
        labels = self.dataset.get_column('labels')
        self.assertEqual(labels, [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9]
        ])

        # contain_column
        self.assertTrue(self.dataset.contain_column('text'))
        self.assertFalse(self.dataset.contain_column('nonexistent'))

    def test_get_column_with_k(self):
        """Test column retrieval with k limit"""
        # Test k=2
        texts = self.dataset.get_column('text', k=2)
        self.assertEqual(texts, ['Hello', 'World'])
        
        # Test k larger than dataset
        texts = self.dataset.get_column('text', k=5)
        self.assertEqual(texts, ['Hello', 'World', 'Test'])
        
        # Test k=0
        texts = self.dataset.get_column('text', k=0)
        self.assertEqual(texts, [])
        
        # Test k=1
        texts = self.dataset.get_column('text', k=1)
        self.assertEqual(texts, ['Hello'])

    def test_get_column_errors(self):
        """Test error handling"""
        # Test non-existent column
        with self.assertRaises(KeyError) as context:
            self.dataset.get_column('nonexistent')
        self.assertIn("not found in dataset", str(context.exception))
        
        # Test negative k
        with self.assertRaises(ValueError) as context:
            self.dataset.get_column('text', k=-1)
        self.assertIn("must be non-negative", str(context.exception))

    def test_get_column_empty_dataset(self):
        """Test with empty dataset"""
        empty_dataset = NestedDataset(Dataset.from_list([]))
        
        # Should return empty list for existing column
        with self.assertRaises(KeyError):
            empty_dataset.get_column('text')

    def test_get_column_types(self):
        """Test return type consistency"""
        # All elements should be strings
        texts = self.dataset.get_column('text')
        self.assertTrue(all(isinstance(x, str) for x in texts))
        
        # All elements should be ints
        scores = self.dataset.get_column('score')
        self.assertTrue(all(isinstance(x, int) for x in scores))
        
        # All elements should be dicts
        metadata = self.dataset.get_column('metadata')
        self.assertTrue(all(isinstance(x, dict) for x in metadata))
        
        # All elements should be lists
        labels = self.dataset.get_column('labels')
        self.assertTrue(all(isinstance(x, list) for x in labels))

    def test_get_column_preserve_order(self):
        """Test that column order is preserved"""
        texts = self.dataset.get_column('text')
        self.assertEqual(texts[0], 'Hello')
        self.assertEqual(texts[1], 'World')
        self.assertEqual(texts[2], 'Test')
        
        # Test with k
        texts = self.dataset.get_column('text', k=2)
        self.assertEqual(texts[0], 'Hello')
        self.assertEqual(texts[1], 'World')

    def test_get(self):
        """Test get method for NestedDataset"""
        # Test with simple data
        simple_data = [
            {'text': 'hello', 'score': 1},
            {'text': 'world', 'score': 2},
            {'text': 'test', 'score': 3}
        ]
        dataset = NestedDataset(Dataset.from_list(simple_data))
        
        # Basic get
        rows = dataset.get(2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], {'text': 'hello', 'score': 1})
        self.assertEqual(rows[1], {'text': 'world', 'score': 2})
        
        # Test with nested structures
        nested_data = [
            {
                'text': 'hello',
                'metadata': {'lang': 'en', 'source': 'web'},
                'tags': [1, 2, 3]
            },
            {
                'text': 'world',
                'metadata': {'lang': 'es', 'source': 'book'},
                'tags': [4, 5, 6]
            }
        ]
        nested_dataset = NestedDataset(Dataset.from_list(nested_data))
        
        # Test nested structure preservation
        rows = nested_dataset.get(1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['metadata']['lang'], 'en')
        self.assertEqual(rows[0]['tags'], [1, 2, 3])
        
        # Test edge cases
        self.assertEqual(dataset.get(0), [])
        self.assertEqual(len(dataset.get(10)), 3)  # More than dataset size
        with self.assertRaises(ValueError):
            dataset.get(-1)
            
        # Test type preservation
        row = dataset.get(1)[0]
        self.assertIsInstance(row, dict)
        self.assertIsInstance(row['text'], str)
        self.assertIsInstance(row['score'], int)

    def test_nested_access(self):
        # simpale test function
        def sample_function(*args, **kwargs):
            return args, kwargs

        # basic function: wrap for simple args
        wrapped_func = wrap_func_with_nested_access(sample_function)

        args = (1, {"key": "value"}, [1, 2, 3])
        kwargs = {"a": 4, "b": {"c": 5}}

        result_args, result_kwargs = wrapped_func(*args, **kwargs)

        for i in range(len(args)):
            self.assertEqual(result_args[i], nested_obj_factory(args[i]))

        for key in kwargs:
            self.assertEqual(result_kwargs[key], nested_obj_factory(kwargs[key]))

        # test nested qeury
        inner_func = lambda x: x
        wrapped_inner_func = wrap_func_with_nested_access(inner_func)

        def outer_func(*args, **kwargs):
            return args, kwargs

        wrapped_outer_func = wrap_func_with_nested_access(outer_func)

        result_args, result_kwargs = wrapped_outer_func(wrapped_inner_func, key=wrapped_inner_func)

        self.assertTrue(callable(result_args[0]))
        self.assertTrue(callable(result_kwargs["key"]))

        # test mixed types
        wrapped_func = wrap_func_with_nested_access(sample_function)

        args = (1, {"meta": {"date": "2023-01-01"}}, [1, 2, 3])
        kwargs = {"a": 4, "b": {"c": 5}, "list_of_dicts": [{"x": 1}, {"y": 2}]}

        result_args, result_kwargs = wrapped_func(*args, **kwargs)

        for i in range(len(args)):
            self.assertEqual(result_args[i], nested_obj_factory(args[i]))

        for key in kwargs:
            self.assertEqual(result_kwargs[key], nested_obj_factory(kwargs[key]))

    def test_nested_obj_factory(self):
        # test dataset
        ds = Dataset.from_dict({"text": ["Hello", "World"]})
        result = nested_obj_factory(ds)
        self.assertIsInstance(result, NestedDataset)

        # test dataset dict
        ds_dict = DatasetDict({"train": ds})
        result = nested_obj_factory(ds_dict)
        self.assertIsInstance(result, NestedDatasetDict)
        self.assertEqual(result["train"], ds)
        mapped_ds_dict = result.map(function=lambda x: {"text": x["text"] + "1"})
        self.assertEqual(mapped_ds_dict["train"]["text"], ["Hello1", "World1"])
        mapped_ds_dict = result.map()
        self.assertEqual(mapped_ds_dict["train"]["text"], ["Hello", "World"])

        # test dict
        input_dict = {"key": "value"}
        result = nested_obj_factory(input_dict)
        self.assertIsInstance(result, NestedQueryDict)
        self.assertEqual(result["key"], "value")

        # test lazy batch
        class MockLazyBatch(LazyBatch):
            def __init__(self):
                self.data = {"key1": {"key2": "value"}}

        lazy_batch = MockLazyBatch()
        result = nested_obj_factory(lazy_batch)
        self.assertIsInstance(result.data, NestedQueryDict)
        self.assertEqual(result.data["key1.key2"], "value")

        # test list of dict
        input_list = [{"a": 1}, {"b": 2}]
        result = nested_obj_factory(input_list)
        self.assertIsInstance(result[0], NestedQueryDict)
        self.assertIsInstance(result[1], NestedQueryDict)
        self.assertEqual(result[0]["a"], 1)
        self.assertEqual(result[1]["b"], 2)

        # test nested list
        input_list = [[{"a": 1}], [{"b": 2}]]
        result = nested_obj_factory(input_list)
        self.assertIsInstance(result[0][0], NestedQueryDict)
        self.assertEqual(result[0][0]["a"], 1)

        # test simple types
        result = nested_obj_factory(42)
        self.assertEqual(result, 42)
        result = nested_obj_factory("hello")
        self.assertEqual(result, "hello")
        result = nested_obj_factory(3.14)
        self.assertEqual(result, 3.14)
        result = nested_obj_factory(None)
        self.assertIsNone(result)

    def test_nested_dataset(self):
        import pyarrow as pa
        table = pa.Table.from_pydict({"text": ["hello", "world"]})
        ds = NestedDataset(table)
        self.assertEqual(ds[0], {"text": "hello"})
        self.assertEqual(ds[1], {"text": "world"})

        # test empty ops
        res = ds.process([])
        self.assertEqual(res, ds)


if __name__ == '__main__':
    unittest.main()
