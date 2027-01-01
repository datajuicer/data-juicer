import inspect
import unittest

import numpy as np
import pyarrow as pa

from data_juicer.ops.base_op import (
    OPERATORS,
    TAGGING_OPS,
    OP,
    Filter,
    Mapper,
    Deduplicator,
    Selector,
    Grouper,
    Aggregator,

    convert_dict_list_to_list_dict,
    convert_list_dict_to_dict_list,
    convert_arrow_to_python,
    catch_map_batches_exception,
    catch_map_single_exception,
    sample_to_dict,
)
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


# ---------------------------------------------------------------------------
# Concrete subclasses for testing abstract base classes
# ---------------------------------------------------------------------------

class IdentityMapper(Mapper):
    _batched_op = False

    def process_single(self, sample):
        return sample


class UpperMapper(Mapper):
    _batched_op = False

    def process_single(self, sample):
        sample['text'] = sample['text'].upper()
        return sample


class BatchedUpperMapper(Mapper):
    _batched_op = True

    def process_batched(self, samples):
        samples['text'] = [t.upper() for t in samples['text']]
        return samples


class LengthFilter(Filter):
    _batched_op = False

    def compute_stats_single(self, sample, context=False):
        sample[Fields.stats] = {
            **sample.get(Fields.stats, {}),
            'text_len': len(sample['text']),
        }
        return sample

    def process_single(self, sample):
        return sample[Fields.stats]['text_len'] >= 5


class ErrorMapper(Mapper):
    _batched_op = False

    def process_single(self, sample):
        raise ValueError('intentional error')



# ---------------------------------------------------------------------------
# Tests for standalone conversion functions
# ---------------------------------------------------------------------------

class ConversionFunctionsTest(DataJuicerTestCaseBase):

    def test_list_dict_to_dict_list(self):
        samples = [{'a': 1, 'b': 2}, {'a': 3, 'b': 4}]
        result = convert_list_dict_to_dict_list(samples)
        self.assertEqual(result, {'a': [1, 3], 'b': [2, 4]})

    def test_list_dict_to_dict_list_single(self):
        samples = [{'x': 'hello'}]
        result = convert_list_dict_to_dict_list(samples)
        self.assertEqual(result, {'x': ['hello']})

    def test_dict_list_to_list_dict(self):
        samples = {'a': [1, 3], 'b': [2, 4]}
        result = convert_dict_list_to_list_dict(samples)
        self.assertEqual(result, [{'a': 1, 'b': 2}, {'a': 3, 'b': 4}])

    def test_dict_list_to_list_dict_single(self):
        samples = {'x': ['hello']}
        result = convert_dict_list_to_list_dict(samples)
        self.assertEqual(result, [{'x': 'hello'}])

    def test_roundtrip_conversion(self):
        original = [{'a': 1, 'b': 'x'}, {'a': 2, 'b': 'y'}]
        roundtripped = convert_dict_list_to_list_dict(
            convert_list_dict_to_dict_list(original))
        self.assertEqual(roundtripped, original)


class ConvertArrowToPythonTest(DataJuicerTestCaseBase):

    def test_passes_dict_through(self):
        @convert_arrow_to_python
        def fn(sample):
            return sample

        d = {'text': ['hello']}
        self.assertEqual(fn(d), d)

    def test_converts_arrow_table(self):
        @convert_arrow_to_python
        def fn(sample):
            return sample

        table = pa.table({'text': ['hello', 'world']})
        result = fn(table)
        self.assertIsInstance(result, dict)
        self.assertEqual(result['text'], ['hello', 'world'])


class SampleToDictTest(DataJuicerTestCaseBase):

    def test_dict_passthrough(self):
        d = {'text': 'hello'}
        self.assertIs(sample_to_dict(d), d)

    def test_arrow_table(self):
        table = pa.table({'text': ['hello']})
        result = sample_to_dict(table)
        self.assertIsInstance(result, dict)
        self.assertEqual(result['text'], ['hello'])

    def test_unsupported_type_raises(self):
        with self.assertRaises(ValueError):
            sample_to_dict([1, 2, 3])


# ---------------------------------------------------------------------------
# Tests for exception-catching wrappers
# ---------------------------------------------------------------------------

class CatchMapBatchesExceptionTest(DataJuicerTestCaseBase):

    def test_normal_execution(self):
        def fn(samples):
            samples['text'] = [t.upper() for t in samples['text']]
            return samples

        wrapped = catch_map_batches_exception(fn)
        result = wrapped({'text': ['hello'], Fields.stats: [{}],
                          Fields.source_file: ['a.txt']})
        self.assertEqual(result['text'], ['HELLO'])

    def test_error_propagates_without_skip(self):
        def fn(samples):
            raise ValueError('boom')

        wrapped = catch_map_batches_exception(fn, skip_op_error=False)
        with self.assertRaises(ValueError):
            wrapped({'text': ['hello']})

    def test_error_skipped_returns_empty(self):
        def fn(samples):
            raise ValueError('boom')

        wrapped = catch_map_batches_exception(fn, skip_op_error=True,
                                              op_name='test_op')
        result = wrapped({'text': ['hello'], 'other': [1]})
        self.assertEqual(result['text'], [])
        self.assertEqual(result[Fields.stats], [])
        self.assertEqual(result[Fields.source_file], [])

    def test_arrow_input_converted(self):
        def fn(samples):
            return samples

        wrapped = catch_map_batches_exception(fn)
        table = pa.table({'text': ['hello'], Fields.stats: [None],
                          Fields.source_file: ['f']})
        result = wrapped(table)
        self.assertEqual(result.to_pydict(), table.to_pydict())


class CatchMapSingleExceptionTest(DataJuicerTestCaseBase):

    def test_unbatched_passthrough(self):
        def fn(sample):
            sample['text'] = sample['text'].upper()
            return sample

        wrapped = catch_map_single_exception(fn)
        result = wrapped({'text': 'hello', 'n': 1})
        self.assertEqual(result['text'], 'HELLO')

    def test_batched_input_unwrapped_and_rewrapped(self):
        def fn(sample):
            sample['text'] = sample['text'].upper()
            return sample

        wrapped = catch_map_single_exception(fn, return_sample=True)
        result = wrapped({'text': ['hello'], 'n': [1]})
        self.assertEqual(result['text'], ['HELLO'])
        self.assertEqual(result['n'], [1])

    def test_batched_error_skipped(self):
        def fn(sample):
            raise ValueError('boom')

        wrapped = catch_map_single_exception(fn, skip_op_error=True,
                                             op_name='test')
        result = wrapped({'text': ['hello'], Fields.stats: [{}],
                          Fields.source_file: ['f']})
        self.assertEqual(result['text'], [])

    def test_batched_error_propagates_without_skip(self):
        def fn(sample):
            raise ValueError('boom')

        wrapped = catch_map_single_exception(fn, skip_op_error=False)
        with self.assertRaises(ValueError):
            wrapped({'text': ['hello'], 'n': [1]})

    def test_return_sample_false(self):
        def fn(sample):
            return len(sample['text'])

        wrapped = catch_map_single_exception(fn, return_sample=False)
        result = wrapped({'text': ['hello'], 'n': [1]})
        self.assertEqual(result, [5])


# ---------------------------------------------------------------------------
# Tests for OPMetaClass
# ---------------------------------------------------------------------------

class OPMetaClassTest(DataJuicerTestCaseBase):

    def test_init_args_stashed(self):
        op = IdentityMapper(text_key='content', batch_size=5)
        self.assertEqual(op._init_kwargs['text_key'], 'content')
        self.assertEqual(op._init_kwargs['batch_size'], 5)
        self.assertEqual(op._init_args, ())


# ---------------------------------------------------------------------------
# Tests for OP base class
# ---------------------------------------------------------------------------

class OPInitTest(DataJuicerTestCaseBase):

    def test_default_keys(self):
        op = IdentityMapper()
        self.assertEqual(op.text_key, 'text')
        self.assertEqual(op.image_key, 'images')
        self.assertEqual(op.audio_key, 'audios')
        self.assertEqual(op.video_key, 'videos')
        self.assertEqual(op.query_key, 'query')
        self.assertEqual(op.response_key, 'response')
        self.assertEqual(op.history_key, 'history')

    def test_custom_keys(self):
        op = IdentityMapper(text_key='content', image_key='imgs')
        self.assertEqual(op.text_key, 'content')
        self.assertEqual(op.image_key, 'imgs')

    def test_default_batch_size_cpu(self):
        op = IdentityMapper()
        self.assertEqual(op.batch_size, 1000)

    def test_custom_batch_size(self):
        op = IdentityMapper(batch_size=32)
        self.assertEqual(op.batch_size, 32)

    def test_accelerator_default(self):
        op = IdentityMapper()
        self.assertEqual(op.accelerator, 'cpu')

    def test_accelerator_override(self):
        op = IdentityMapper(accelerator='cuda')
        self.assertEqual(op.accelerator, 'cuda')
        self.assertEqual(op.batch_size, 10)

    def test_skip_op_error_default_false(self):
        op = IdentityMapper()
        self.assertFalse(op.skip_op_error)

    def test_memory_string_parsed(self):
        op = IdentityMapper(memory='2GB')
        self.assertAlmostEqual(op.memory, 2.0, places=1)

    def test_ray_execution_mode_valid(self):
        for mode in [None, 'actor', 'task']:
            op = IdentityMapper(ray_execution_mode=mode)
            self.assertEqual(op.ray_execution_mode, mode)

    def test_ray_execution_mode_invalid(self):
        with self.assertRaises(AssertionError):
            IdentityMapper(ray_execution_mode='invalid')

    def test_index_key_default_none(self):
        op = IdentityMapper()
        self.assertIsNone(op.index_key)

    def test_work_dir(self):
        op = IdentityMapper(work_dir='/tmp/test')
        self.assertEqual(op.work_dir, '/tmp/test')

    def test_turbo_default_false(self):
        op = IdentityMapper()
        self.assertFalse(op.turbo)


class OPFingerprintTest(DataJuicerTestCaseBase):

    def test_deterministic(self):
        op1 = IdentityMapper(batch_size=10)
        op2 = IdentityMapper(batch_size=10)
        self.assertEqual(op1._fingerprint_bytes(), op2._fingerprint_bytes())

    def test_different_params_different_fingerprint(self):
        op1 = IdentityMapper(batch_size=10)
        op2 = IdentityMapper(batch_size=20)
        self.assertNotEqual(op1._fingerprint_bytes(),
                            op2._fingerprint_bytes())

    def test_work_dir_excluded(self):
        op1 = IdentityMapper(work_dir='/tmp/a')
        op2 = IdentityMapper(work_dir='/tmp/b')
        self.assertEqual(op1._fingerprint_bytes(), op2._fingerprint_bytes())

    def test_init_args_excluded(self):
        op1 = IdentityMapper(batch_size=10)
        op2 = IdentityMapper(batch_size=10)
        op1._init_kwargs = {'work_dir': '/different'}
        self.assertEqual(op1._fingerprint_bytes(), op2._fingerprint_bytes())


class OPPropertyTest(DataJuicerTestCaseBase):

    def test_is_batched_op_default(self):
        op = IdentityMapper()
        self.assertFalse(op.is_batched_op())

    def test_is_batched_op_class_attr(self):
        op = BatchedUpperMapper()
        self.assertTrue(op.is_batched_op())

    def test_is_batched_op_batch_mode_override(self):
        op = IdentityMapper(batch_mode=True)
        self.assertTrue(op.is_batched_op())

    def test_is_batched_op_conflict_raises(self):
        class ForcedBatched(Mapper):
            _batched_op = True
            def process_batched(self, samples):
                return samples
        with self.assertRaises(ValueError):
            ForcedBatched(batch_mode=False).is_batched_op()

    def test_use_cuda_cpu(self):
        op = IdentityMapper(accelerator='cpu')
        self.assertFalse(op.use_cuda())

    def test_use_ray_actor_explicit_actor(self):
        op = IdentityMapper(ray_execution_mode='actor')
        self.assertTrue(op.use_ray_actor())

    def test_use_ray_actor_explicit_task(self):
        op = IdentityMapper(ray_execution_mode='task')
        self.assertFalse(op.use_ray_actor())

    def test_empty_history_standalone(self):
        op = IdentityMapper()
        h = op.empty_history()
        self.assertIsInstance(h, np.ndarray)
        self.assertEqual(h.shape, (0, 0))


class OPParameterMethodsTest(DataJuicerTestCaseBase):

    def test_remove_extra_parameters_default(self):
        params = {'self': None, 'x': 1, 'y': 2, '_private': 3}
        op = IdentityMapper()
        result = op.remove_extra_parameters(params)
        self.assertNotIn('self', result)
        self.assertNotIn('_private', result)
        self.assertEqual(result, {'x': 1, 'y': 2})

    def test_remove_extra_parameters_with_keys(self):
        params = {'a': 1, 'b': 2, 'c': 3}
        op = IdentityMapper()
        result = op.remove_extra_parameters(params, keys=['b'])
        self.assertEqual(result, {'a': 1, 'c': 3})

    def test_add_parameters_deep_copy(self):
        op = IdentityMapper()
        init_dict = {'a': [1, 2]}
        result = op.add_parameters(init_dict, b=3)
        self.assertEqual(result, {'a': [1, 2], 'b': 3})
        result['a'].append(99)
        self.assertEqual(init_dict['a'], [1, 2])


# ---------------------------------------------------------------------------
# Tests for OP.run (column injection)
# ---------------------------------------------------------------------------

class OPRunTest(DataJuicerTestCaseBase):

    def test_run_adds_index_column(self):
        from data_juicer.core.data import NestedDataset
        ds = NestedDataset.from_list([{'text': 'a'}, {'text': 'b'}])
        op = IdentityMapper(index_key='idx')
        result = op.run(ds)
        self.assertIn('idx', result.features)
        self.assertEqual(list(result['idx']), [0, 1])


# ---------------------------------------------------------------------------
# Tests for Mapper
# ---------------------------------------------------------------------------

class MapperInitSubclassTest(DataJuicerTestCaseBase):

    def test_override_process_raises(self):
        with self.assertRaises(TypeError):
            class BadMapper(Mapper):
                def process(self, sample):
                    return sample

    def test_override_process_single_ok(self):
        class GoodMapper(Mapper):
            def process_single(self, sample):
                return sample
        op = GoodMapper()
        self.assertIsNotNone(op)


class MapperProcessTest(DataJuicerTestCaseBase):

    def test_single_process(self):
        op = UpperMapper()
        result = op.process({'text': 'hello'})
        self.assertEqual(result['text'], 'HELLO')

    def test_batched_from_single_fallback(self):
        op = IdentityMapper()
        samples = {'text': ['a', 'b'], 'n': [1, 2]}
        result = op.process_batched(samples)
        self.assertEqual(result['text'], ['a', 'b'])
        self.assertEqual(result['n'], [1, 2])

    def test_batched_process_adds_new_keys(self):
        class AddKeyMapper(Mapper):
            _batched_op = False
            def process_single(self, sample):
                sample['length'] = len(sample['text'])
                return sample

        op = AddKeyMapper()
        samples = {'text': ['hi', 'hello']}
        result = op.process_batched(samples)
        self.assertEqual(result['length'], [2, 5])

    def test_mapper_run_maps_dataset(self):
        from data_juicer.core.data import NestedDataset
        ds = NestedDataset.from_list([
            {'text': 'hello'},
            {'text': 'world'},
        ])
        op = UpperMapper()
        result = op.run(ds)
        texts = list(result['text'])
        self.assertEqual(texts, ['HELLO', 'WORLD'])

    def test_mapper_callable(self):
        op = UpperMapper()
        result = op({'text': 'hello'})
        self.assertEqual(result['text'], 'HELLO')


class MapperErrorHandlingTest(DataJuicerTestCaseBase):

    def test_error_propagates_by_default(self):
        op = ErrorMapper(skip_op_error=False)
        with self.assertRaises(ValueError):
            op.process({'text': 'hello'})

    def test_error_skipped_when_configured(self):
        op = ErrorMapper(skip_op_error=True)
        result = op.process({'text': ['hello'], Fields.stats: [{}],
                             Fields.source_file: ['f'], 'n': [1]})
        self.assertEqual(result['text'], [])


# ---------------------------------------------------------------------------
# Tests for Filter
# ---------------------------------------------------------------------------

class FilterInitSubclassTest(DataJuicerTestCaseBase):

    def test_override_process_raises(self):
        with self.assertRaises(TypeError):
            class BadFilter(Filter):
                def process(self, sample):
                    return True

    def test_override_compute_stats_raises(self):
        with self.assertRaises(TypeError):
            class BadFilter(Filter):
                def compute_stats(self, sample):
                    return sample


class FilterGetKeepBooleanTest(DataJuicerTestCaseBase):

    def test_normal_ranges(self):
        test_cases = [
            (True, True, False, 5, 1, 10, True),
            (True, True, False, 5, None, 10, True),
            (True, True, False, 5, 1, None, True),
            (True, True, False, 5, None, None, True),
            (True, True, False, 5, 1, 5, True),
            (True, True, False, 5, 5, 10, True),
            (True, True, False, 5, 5, 5, True),
            (True, True, False, 5, 1, 4, False),
            (True, True, False, 5, 6, 10, False),
            (True, False, False, 5, 1, 10, True),
            (True, False, False, 5, 5, 10, True),
            (True, False, False, 5, 1, 5, False),
            (False, True, False, 5, 1, 10, True),
            (False, True, False, 5, 5, 10, False),
            (False, True, False, 5, 1, 5, True),
            (True, True, True, 5, 1, 10, False),
            (True, True, True, 5, None, 10, False),
            (True, True, True, 5, 1, None, False),
            (True, True, True, 5, None, None, False),
            (True, True, True, 5, 1, 5, True),
            (True, True, True, 5, 5, 10, True),
            (True, True, True, 5, 5, 5, True),
            (False, True, True, 5, 1, 5, True),
            (False, True, True, 5, 5, 10, False),
            (False, True, True, 5, 5, 5, True),
            (True, False, True, 5, 1, 5, False),
            (True, False, True, 5, 5, 10, True),
            (True, False, True, 5, 5, 5, True),
            (False, False, True, 5, 1, 5, False),
            (False, False, True, 5, 5, 10, False),
            (False, False, True, 5, 5, 5, False),
        ]
        for tc in test_cases:
            min_ci, max_ci, rev, val, mn, mx, tgt = tc
            op = LengthFilter(min_closed_interval=min_ci,
                              max_closed_interval=max_ci,
                              reversed_range=rev)
            self.assertEqual(op.get_keep_boolean(val, mn, mx), tgt,
                             msg=f'Failed for {tc}')


class FilterProcessTest(DataJuicerTestCaseBase):

    def test_compute_stats_batched_default(self):
        op = LengthFilter()
        samples = {
            'text': ['hi', 'hello world'],
            Fields.stats: [{}, {}],
        }
        result = op.compute_stats_batched(samples)
        self.assertEqual(result[Fields.stats][0]['text_len'], 2)
        self.assertEqual(result[Fields.stats][1]['text_len'], 11)

    def test_process_batched_default(self):
        op = LengthFilter()
        samples = {
            Fields.stats: [
                {'text_len': 3},
                {'text_len': 10},
            ],
        }
        result = list(op.process_batched(samples))
        self.assertEqual(result, [False, True])

    def test_filter_run_filters_dataset(self):
        from data_juicer.core.data import NestedDataset
        ds = NestedDataset.from_list([
            {'text': 'hi'},
            {'text': 'hello world'},
            {'text': 'ab'},
        ])
        op = LengthFilter()
        result = op.run(ds)
        texts = sorted(result['text'])
        self.assertEqual(texts, ['hello world'])

    def test_filter_callable_calls_compute_stats(self):
        op = LengthFilter()
        sample = {'text': 'hello', Fields.stats: {}}
        result = op(sample)
        self.assertIn('text_len', result[Fields.stats])

    def test_filter_reversed_range(self):
        op = LengthFilter(reversed_range=True)
        self.assertTrue(op.get_keep_boolean(3, 5, 10))
        self.assertFalse(op.get_keep_boolean(7, 5, 10))


class FilterRunOptionsTest(DataJuicerTestCaseBase):

    def test_run_appends_stats_without_rewriting_input(self):
        from data_juicer.core.data import NestedDataset, add_same_content_to_new_column

        dataset = NestedDataset.from_dict({'text': ['hi', 'hello world', 'another']})
        op = LengthFilter(auto_op_parallelism=False)
        baseline = dataset.map(
            add_same_content_to_new_column,
            fn_kwargs={'new_column_name': Fields.stats, 'initial_value': {}},
        )
        initialized = OP.run(op, dataset)
        self.assertEqual(initialized.features, baseline.features)
        self.assertEqual(initialized.to_list(), baseline.to_list())
        self.assertEqual(
            initialized.data.column('text').chunk(0).buffers()[2].address,
            dataset.data.column('text').chunk(0).buffers()[2].address,
        )
        self.assertEqual(op.run(dataset).to_list(), [
            {'text': 'hello world', Fields.stats: {'text_len': 11}},
            {'text': 'another', Fields.stats: {'text_len': 7}},
        ])

    def test_run_preserves_indexed_order_and_duplicates(self):
        from data_juicer.core.data import NestedDataset

        dataset = NestedDataset.from_dict({'text': ['hi', 'hello world', 'another']})
        indexed = dataset.select([2, 0, 1, 2])
        result = LengthFilter(auto_op_parallelism=False).run(indexed)
        self.assertEqual(result.to_list(), [
            {'text': 'another', Fields.stats: {'text_len': 7}},
            {'text': 'hello world', Fields.stats: {'text_len': 11}},
            {'text': 'another', Fields.stats: {'text_len': 7}},
        ])

    def test_run_reduce_false(self):
        from data_juicer.core.data import NestedDataset
        ds = NestedDataset.from_list([
            {'text': 'hi'},
            {'text': 'hello world'},
        ])
        op = LengthFilter()
        result = op.run(ds, reduce=False)
        self.assertEqual(len(result), 2)
        self.assertIn(Fields.stats, result.features)


# ---------------------------------------------------------------------------
# Tests for Deduplicator, Selector, Grouper, Aggregator, Pipeline
# ---------------------------------------------------------------------------

class DeduplicatorTest(DataJuicerTestCaseBase):

    def _make_dedup(self, **kwargs):
        import hashlib

        class HashDedup(Deduplicator):
            def compute_hash(self, sample):
                sample['__dj__hash'] = hashlib.md5(
                    sample['text'].encode()).hexdigest()
                return sample

            def process(self, dataset, show_num=0):
                seen = set()
                keep = []
                dups = []
                for i, h in enumerate(dataset['__dj__hash']):
                    if h not in seen:
                        seen.add(h)
                        keep.append(i)
                    else:
                        dups.append((i, h))
                return dataset.select(keep).remove_columns(
                    ['__dj__hash']), dups

        return HashDedup(**kwargs)

    def test_run_reduce_true_deduplicates(self):
        from data_juicer.core.data import NestedDataset
        ds = NestedDataset.from_list([
            {'text': 'hello'}, {'text': 'world'}, {'text': 'hello'},
        ])
        op = self._make_dedup()
        result = op.run(ds, reduce=True)
        self.assertEqual(len(result), 2)
        self.assertEqual(list(result['text']), ['hello', 'world'])

    def test_run_reduce_false_keeps_all_with_hash(self):
        from data_juicer.core.data import NestedDataset
        ds = NestedDataset.from_list([
            {'text': 'hello'}, {'text': 'world'}, {'text': 'hello'},
        ])
        op = self._make_dedup()
        result = op.run(ds, reduce=False)
        self.assertEqual(len(result), 3)
        self.assertIn('__dj__hash', result.features)
        self.assertEqual(result['__dj__hash'][0], result['__dj__hash'][2])
        self.assertNotEqual(result['__dj__hash'][0], result['__dj__hash'][1])

    def test_compute_hash_wrapped_skip_op_error(self):
        from data_juicer.core.data import NestedDataset

        class FailDedup(Deduplicator):
            def compute_hash(self, sample):
                raise RuntimeError('hash failed')
            def process(self, dataset, show_num=0):
                return dataset, []

        op = FailDedup(skip_op_error=True)
        ds = NestedDataset.from_list([{'text': 'a'}])
        result = op.run(ds, reduce=False)
        self.assertEqual(len(result), 0)

    def test_compute_hash_wrapped_error_propagates(self):
        from data_juicer.core.data import NestedDataset

        class FailDedup(Deduplicator):
            def compute_hash(self, sample):
                raise RuntimeError('hash failed')
            def process(self, dataset, show_num=0):
                return dataset, []

        op = FailDedup(skip_op_error=False)
        ds = NestedDataset.from_list([{'text': 'a'}])
        with self.assertRaises(RuntimeError):
            op.run(ds, reduce=False)


class SelectorTest(DataJuicerTestCaseBase):

    def test_run_selects_at_dataset_level(self):
        from data_juicer.core.data import NestedDataset

        class TopNSelector(Selector):
            def process(self, dataset):
                return dataset.select(range(min(2, len(dataset))))

        ds = NestedDataset.from_list([
            {'text': 'a'}, {'text': 'b'}, {'text': 'c'},
        ])
        op = TopNSelector()
        result = op.run(ds)
        self.assertEqual(len(result), 2)
        self.assertEqual(list(result['text']), ['a', 'b'])


class GrouperRunTest(DataJuicerTestCaseBase):

    def test_run_creates_nested_dataset(self):
        from data_juicer.core.data import NestedDataset

        class SimpleGrouper(Grouper):
            def process(self, dataset):
                return [{'text': ['a', 'b']}, {'text': ['c']}]

        ds = NestedDataset.from_list([
            {'text': 'a'}, {'text': 'b'}, {'text': 'c'},
        ])
        op = SimpleGrouper()
        result = op.run(ds)
        self.assertEqual(len(result), 2)
        self.assertEqual(result['text'][0], ['a', 'b'])
        self.assertEqual(result['text'][1], ['c'])


class AggregatorRunTest(DataJuicerTestCaseBase):

    def test_run_adds_batch_meta(self):
        from data_juicer.core.data import NestedDataset

        class SimpleAgg(Aggregator):
            def process_single(self, sample):
                sample['summary'] = 'done'
                return sample

        ds = NestedDataset.from_list([
            {'text': ['a', 'b']},
            {'text': ['c']},
        ])
        op = SimpleAgg()
        result = op.run(ds)
        self.assertIn(Fields.batch_meta, result.features)
        self.assertEqual(list(result['summary']), ['done', 'done'])

    def test_run_preserves_existing_batch_meta(self):
        from data_juicer.core.data import NestedDataset

        class SimpleAgg(Aggregator):
            def process_single(self, sample):
                sample['summary'] = 'done'
                return sample

        ds = NestedDataset.from_list([
            {'text': ['a'], Fields.batch_meta: {'existing': True}},
        ])
        op = SimpleAgg()
        result = op.run(ds)
        self.assertEqual(result[Fields.batch_meta][0], {'existing': True})


class TestBaseParamsSync(unittest.TestCase):
    """
    Reflection-based tests to ensure _BASE_PARAMS stays in sync with
    actual kwargs usage in __init__ methods.
    """

    def _extract_kwargs_keys(self, cls):
        """Extract all kwargs access keys from a class's __init__ source.

        Matches: kwargs.get("key", ...), kwargs.pop("key", ...), kwargs["key"]
        """
        import ast
        import textwrap

        source = inspect.getsource(cls.__init__)
        source = textwrap.dedent(source)
        tree = ast.parse(source)

        keys = set()
        for node in ast.walk(tree):
            # Match: kwargs.get("key", ...) or kwargs.pop("key", ...)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("get", "pop")
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "kwargs"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                keys.add(node.args[0].value)
            # Match: kwargs["key"]
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "kwargs"
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            ):
                keys.add(node.slice.value)
        return keys

    def test_op_base_params_covers_all_kwargs_access(self):
        """Every kwargs access key in OP.__init__ must appear in OP._BASE_PARAMS."""
        kwargs_keys = self._extract_kwargs_keys(OP)
        base_params_keys = set(OP._BASE_PARAMS.keys())

        missing = kwargs_keys - base_params_keys
        self.assertEqual(
            missing,
            set(),
            f"OP.__init__ uses kwargs for keys not in _BASE_PARAMS: {sorted(missing)}",
        )

    def test_filter_base_params_covers_all_kwargs_access(self):
        """Every kwargs access key in Filter.__init__ must appear in Filter._BASE_PARAMS."""
        kwargs_keys = self._extract_kwargs_keys(Filter)
        base_params_keys = set(Filter._BASE_PARAMS.keys())

        missing = kwargs_keys - base_params_keys
        self.assertEqual(
            missing,
            set(),
            f"Filter.__init__ uses kwargs for keys not in _BASE_PARAMS: {sorted(missing)}",
        )

    def test_op_base_params_no_extra_keys(self):
        """_BASE_PARAMS should not have stale keys that aren't actually used."""
        kwargs_keys = self._extract_kwargs_keys(OP)
        base_params_keys = set(OP._BASE_PARAMS.keys())

        extra = base_params_keys - kwargs_keys
        if extra:
            import warnings

            warnings.warn(
                f"OP._BASE_PARAMS has keys not found in kwargs access: {sorted(extra)}. "
                f"Verify these are intentional."
            )

    def test_all_op_subclasses_declare_supported_exec_modes(self):
        """
        Every direct OP subclass must have _supported_exec_modes defined
        and it must be a non-empty tuple of valid mode strings.
        """
        valid_modes = {"default", "ray", "ray_partitioned"}
        for klass in OP.__subclasses__():
            self.assertTrue(
                hasattr(klass, "_supported_exec_modes"),
                f"{klass.__name__} missing _supported_exec_modes",
            )
            modes = klass._supported_exec_modes
            self.assertIsInstance(modes, tuple, f"{klass.__name__}._supported_exec_modes must be a tuple")
            self.assertTrue(len(modes) > 0, f"{klass.__name__}._supported_exec_modes is empty")
            for m in modes:
                self.assertIn(
                    m,
                    valid_modes,
                    f"{klass.__name__}._supported_exec_modes contains invalid mode '{m}'",
                )

    def test_deduplicator_supported_exec_modes_are_exact(self):
        """
        Deduplicators are mode-specific: the non-Ray implementations only work
        in default mode, and the Ray implementations only in the Ray modes.
        Assert the exact tuples so a wrong declaration cannot regress silently.
        """
        from data_juicer.ops import deduplicator as dedup_module

        expected = {
            "DocumentDeduplicator": ("default",),
            "DocumentLineDeduplicator": ("default",),
            "DocumentMinhashDeduplicator": ("default",),
            "DocumentSimhashDeduplicator": ("default",),
            "ImageDeduplicator": ("default",),
            "VideoDeduplicator": ("default",),
            "RayBasicDeduplicator": ("ray", "ray_partitioned"),
            "RayDocumentDeduplicator": ("ray", "ray_partitioned"),
            "RayImageBTSMinhashDeduplicator": ("ray", "ray_partitioned"),
            "RayImageDeduplicator": ("ray", "ray_partitioned"),
            "RayVideoDeduplicator": ("ray", "ray_partitioned"),
            "RayBTSMinhashDeduplicator": ("ray", "ray_partitioned"),
            "RayBTSMinhashCppDeduplicator": ("ray", "ray_partitioned"),
            "RayImageBTSMinhashDeduplicator": ("ray", "ray_partitioned"),
        }

        for name, expected_modes in expected.items():
            klass = getattr(dedup_module, name)
            self.assertEqual(
                klass._supported_exec_modes,
                expected_modes,
                f"{name}._supported_exec_modes should be {expected_modes}",
            )

        # Guard against new deduplicators silently inheriting the wrong modes.
        discovered = {
            n for n in dir(dedup_module) if n.endswith("Deduplicator") and isinstance(getattr(dedup_module, n), type)
        }
        self.assertEqual(
            discovered,
            set(expected),
            "deduplicator set changed; add the new op to the expected exec-modes map",
        )

    def test_base_deduplicator_class_is_default_only(self):
        """The Deduplicator base class must not advertise Ray support."""
        from data_juicer.ops.base_op import Deduplicator

        self.assertEqual(Deduplicator._supported_exec_modes, ("default",))


class UntouchedArrowColumnsTest(DataJuicerTestCaseBase):

    def setUp(self):
        self.table = pa.table({
            'text': ['a', 'b'],
            'emb': pa.FixedSizeListArray.from_arrays(pa.array(np.arange(8, dtype=np.float32)), 4),
            'image_bytes': pa.array([[b'x'], [b'y']], type=pa.list_(pa.binary())),
        })

    def _assert_untouched(self, result):
        for name in ('emb', 'image_bytes'):
            self.assertEqual(result.schema.field(name).type, self.table.schema.field(name).type)
            self.assertEqual(
                [b.address for b in result[name].chunk(0).buffers() if b],
                [b.address for b in self.table[name].chunk(0).buffers() if b],
            )

    def test_batched_mapper_reuses_untouched_buffers(self):
        result = BatchedUpperMapper().process(self.table)
        self.assertEqual(result['text'].to_pylist(), ['A', 'B'])
        self._assert_untouched(result)

    def test_declared_output_features(self):
        from datasets import Value

        class ScoreMapper(Mapper):
            _batched_op = True

            def _get_output_features(self, input_features):
                return {'score': Value('float32')}

            def process_batched(self, samples):
                samples['score'] = [0.5 for _ in samples['text']]
                return samples

        result = ScoreMapper().process(self.table)
        self.assertEqual(result.schema.field('score').type, pa.float32())
        self._assert_untouched(result)

    def test_rewritten_column_keeps_new_precision(self):

        class ScaleMapper(Mapper):
            _batched_op = True

            def process_batched(self, samples):
                samples['emb'] = [[0.1] * 4 for _ in samples['emb']]
                return samples

        result = ScaleMapper().process(self.table)
        self.assertEqual(result['emb'].to_pylist(), [[0.1] * 4] * 2)

    def test_fused_filter_and_conditional_mappers_keep_uniform_batch_schema(self):
        from unittest.mock import patch

        from ray.data._internal.arrow_ops import transform_pyarrow
        from ray.data.block import BlockAccessor

        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.ops.fused_sequential_batch_op import FusedSequentialBatchOp
        from data_juicer.ops.mapper.nlpcda_zh_mapper import NlpcdaZhMapper

        rich = pa.table(
            {
                'emb': pa.array([[1.0, 2.0], [3.0, 4.0]], type=pa.list_(pa.float32(), 2)),
                'meta_f32': pa.StructArray.from_arrays([pa.array([1.5, 2.5], type=pa.float32())], names=['score']),
                'kv': pa.array([[('a', 1)], [('b', 2)]], type=pa.map_(pa.string(), pa.int32())),
                'cat': pa.DictionaryArray.from_arrays(pa.array([0, 1], type=pa.int8()), pa.array(['x', 'y'])),
            }
        )
        fused = FusedSequentialBatchOp(fused_ops=[TextLengthFilter(min_len=2)])
        blocks = [
            BlockAccessor.for_block(BlockAccessor.batch_to_block(fused.process(rich.append_column('text', pa.array(t))))).to_arrow()
            for t in (['aa', 'bb'], ['aa', 'b'])
        ]
        self.assertEqual(transform_pyarrow.concat(blocks, promote_types=True).num_rows, 3)

        mapper = NlpcdaZhMapper()
        mapper.aug_pipeline = [object()]
        with patch.object(mapper, '_augment_text', side_effect=[[], [], ['aug'], []]):
            m_blocks = [
                BlockAccessor.for_block(
                    BlockAccessor.batch_to_block(mapper.process(rich.append_column('text', pa.array(t))))
                ).to_arrow()
                for t in (['aa', 'bb'], ['cc', 'dd'])
            ]
        self.assertEqual(transform_pyarrow.concat(m_blocks, promote_types=True).num_rows, 5)

    def test_batched_python_function_gets_lazy_batch(self):
        from data_juicer.core.data import NestedDataset
        from data_juicer.ops.mapper.python_lambda_mapper import PythonLambdaMapper

        op = PythonLambdaMapper('lambda samples: samples', batched=True)
        self._assert_untouched(op.process(self.table))
        dataset = NestedDataset.from_dict({'text': ['a', 'b']})
        self.assertEqual(op.run(dataset)['text'], ['a', 'b'])

    def test_empty_table_and_fused_stage_with_leading_wide_column(self):
        from unittest.mock import patch

        from datasets.formatting.formatting import PythonFormatter

        from data_juicer.ops.fused_sequential_batch_op import FusedSequentialBatchOp

        empty_out = BatchedUpperMapper().process(self.table.slice(0, 0))
        self.assertEqual(empty_out.num_rows, 0)
        self.assertEqual(empty_out.schema.field('emb').type, self.table.schema.field('emb').type)

        leading_blob = self.table.select(['image_bytes', 'emb', 'text'])
        orig_format = PythonFormatter.format_column
        formatted = []
        with patch.object(
            PythonFormatter,
            'format_column',
            autospec=True,
            side_effect=lambda fmt, pa_t: (formatted.extend(pa_t.column_names), orig_format(fmt, pa_t))[1],
        ):
            fused_out = FusedSequentialBatchOp(fused_ops=[BatchedUpperMapper()]).process(leading_blob)
        self.assertEqual(formatted, ['text'])
        self.assertEqual(
            [b.address for b in fused_out['image_bytes'].chunk(0).buffers() if b],
            [b.address for b in leading_blob['image_bytes'].chunk(0).buffers() if b],
        )


if __name__ == '__main__':
    unittest.main()
