"""
Comprehensive tests for PartitionSizeOptimizer.

Tests cover:
- Modality detection (TEXT, IMAGE, AUDIO, VIDEO, MULTIMODAL)
- Resource detection (CPU, memory, GPU)
- Partition size calculations
- Target size configuration
- Edge cases (small datasets, large datasets, skewed data)
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch, PropertyMock

from jsonargparse import Namespace
from loguru import logger

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class MockDataset:
    """Mock dataset for testing partition size optimizer."""

    def __init__(self, samples, total_count=None):
        self._samples = samples
        self._total_count = total_count or len(samples)

    def count(self):
        return self._total_count

    def __len__(self):
        return self._total_count

    def get(self, n):
        return self._samples[:n]

    def take(self, n):
        return self._samples[:n]


class PartitionSizeOptimizerTest(DataJuicerTestCaseBase):
    """Tests for PartitionSizeOptimizer."""

    def setUp(self):
        super().setUp()
        self.cfg = Namespace()
        self.cfg.text_key = "text"
        self.cfg.image_key = "images"
        self.cfg.audio_key = "audios"
        self.cfg.video_key = "videos"

    # ==================== Modality Detection Tests ====================

    def test_detect_modality_text_only(self):
        """Test detection of pure text modality."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)

        sample = {"text": "This is a text sample", "images": [], "audios": [], "videos": []}
        modality = optimizer.detect_modality(sample)

        self.assertEqual(modality, ModalityType.TEXT)

    def test_detect_modality_image_only(self):
        """Test detection of pure image modality."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)

        sample = {"text": "", "images": ["img1.jpg", "img2.jpg"], "audios": [], "videos": []}
        modality = optimizer.detect_modality(sample)

        self.assertEqual(modality, ModalityType.IMAGE)

    def test_detect_modality_audio_only(self):
        """Test detection of pure audio modality."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)

        sample = {"text": "", "images": [], "audios": ["audio1.mp3"], "videos": []}
        modality = optimizer.detect_modality(sample)

        self.assertEqual(modality, ModalityType.AUDIO)

    def test_detect_modality_video_only(self):
        """Test detection of pure video modality."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)

        sample = {"text": "", "images": [], "audios": [], "videos": ["video1.mp4"]}
        modality = optimizer.detect_modality(sample)

        self.assertEqual(modality, ModalityType.VIDEO)

    def test_detect_modality_multimodal(self):
        """Test detection of multimodal content."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)

        # Text + Image
        sample = {"text": "Caption", "images": ["img.jpg"], "audios": [], "videos": []}
        modality = optimizer.detect_modality(sample)
        self.assertEqual(modality, ModalityType.MULTIMODAL)

        # Text + Audio
        sample = {"text": "Transcript", "images": [], "audios": ["audio.mp3"], "videos": []}
        modality = optimizer.detect_modality(sample)
        self.assertEqual(modality, ModalityType.MULTIMODAL)

        # Image + Video
        sample = {"text": "", "images": ["img.jpg"], "audios": [], "videos": ["video.mp4"]}
        modality = optimizer.detect_modality(sample)
        self.assertEqual(modality, ModalityType.MULTIMODAL)

    def test_detect_modality_empty_sample(self):
        """Test detection with empty sample defaults to TEXT."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)

        sample = {"text": "", "images": [], "audios": [], "videos": []}
        modality = optimizer.detect_modality(sample)

        self.assertEqual(modality, ModalityType.TEXT)

    def test_detect_modality_missing_keys(self):
        """Test detection with missing keys defaults to TEXT."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)

        sample = {}  # No keys at all
        modality = optimizer.detect_modality(sample)

        self.assertEqual(modality, ModalityType.TEXT)

    # ==================== Target Partition Size Tests ====================

    def test_calculate_target_partition_mb_from_config(self):
        """Test that configured target_size_mb is used."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        self.cfg.partition = Namespace()
        self.cfg.partition.target_size_mb = 512

        optimizer = PartitionSizeOptimizer(self.cfg)
        target = optimizer.calculate_target_partition_mb(available_memory_gb=32)

        self.assertEqual(target, 512)

    def test_nonpositive_targets_apply_minimums_with_warnings(self):
        from data_juicer.core.executor.partition_size_optimizer import (
            DataCharacteristics,
            LocalResources,
            ModalityType,
            PartitionSizeOptimizer,
        )

        local_resources = LocalResources(
            cpu_cores=8,
            available_memory_gb=16.0,
            total_memory_gb=32.0,
            gpu_count=0,
        )
        image_characteristics = DataCharacteristics(
            primary_modality=ModalityType.IMAGE,
            modality_distribution={ModalityType.IMAGE: 100},
            avg_text_length=0.0,
            avg_images_per_sample=1.0,
            avg_audio_per_sample=0.0,
            avg_video_per_sample=0.0,
            total_samples=100,
            sample_size_analyzed=100,
            memory_per_sample_mb=1.0,
            processing_complexity_score=1.0,
            data_skew_factor=0.0,
        )

        for target_mb in (0, -64):
            with self.subTest(target_mb=target_mb):
                self.cfg.partition = Namespace(target_size_mb=target_mb)
                optimizer = PartitionSizeOptimizer(self.cfg)
                warning_messages = []
                sink_id = logger.add(
                    lambda message: warning_messages.append(str(message)),
                    level="WARNING",
                    format="{message}",
                )
                try:
                    text_size = optimizer.calculate_text_partition_size_simple(1000, 1.0, target_mb)
                    image_size = optimizer.calculate_resource_aware_partition_size(
                        image_characteristics,
                        local_resources,
                        None,
                        1.0,
                    )
                    max_size_mb = optimizer.calculate_optimal_max_size_mb(
                        image_characteristics,
                        local_resources,
                        None,
                        1.0,
                    )
                finally:
                    logger.remove(sink_id)

                self.assertEqual(text_size, 100)
                self.assertEqual(image_size, 10)
                self.assertEqual(max_size_mb, 32)
                warnings_text = "".join(warning_messages)
                self.assertIn("optimizer minimum of 100 samples", warnings_text)
                self.assertIn("optimizer minimum of 10 samples", warnings_text)
                self.assertIn("optimizer minimum of 32 MB", warnings_text)

    def test_calculate_target_partition_mb_low_memory(self):
        """Test dynamic target with low memory (<16GB)."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)
        target = optimizer.calculate_target_partition_mb(available_memory_gb=8)

        self.assertEqual(target, 32)

    def test_calculate_target_partition_mb_medium_memory(self):
        """Test dynamic target with medium memory (16-64GB)."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)
        target = optimizer.calculate_target_partition_mb(available_memory_gb=32)

        self.assertEqual(target, 64)

    def test_calculate_target_partition_mb_high_memory(self):
        """Test dynamic target with high memory (64-256GB)."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)
        target = optimizer.calculate_target_partition_mb(available_memory_gb=128)

        self.assertEqual(target, 128)

    def test_calculate_target_partition_mb_very_high_memory(self):
        """Test dynamic target with very high memory (>256GB)."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)
        target = optimizer.calculate_target_partition_mb(available_memory_gb=512)

        self.assertEqual(target, 256)

    # ==================== Resource Detection Tests ====================

    def test_detect_local_resources(self):
        """Test local resource detection."""
        from data_juicer.core.executor.partition_size_optimizer import ResourceDetector

        resources = ResourceDetector.detect_local_resources()

        self.assertIsNotNone(resources)
        self.assertGreater(resources.cpu_cores, 0)
        self.assertGreater(resources.available_memory_gb, 0)
        self.assertGreater(resources.total_memory_gb, 0)
        self.assertGreaterEqual(resources.gpu_count, 0)

    def test_detect_ray_cluster_not_initialized(self):
        """Test Ray cluster detection when Ray is not initialized."""
        from data_juicer.core.executor.partition_size_optimizer import ResourceDetector

        with patch('ray.is_initialized', return_value=False):
            resources = ResourceDetector.detect_ray_cluster()

        self.assertIsNone(resources)

    def test_calculate_optimal_worker_count_basic(self):
        """Test optimal worker count calculation."""
        from data_juicer.core.executor.partition_size_optimizer import (
            LocalResources,
            ResourceDetector,
        )

        local_resources = LocalResources(
            cpu_cores=16,
            available_memory_gb=32,
            total_memory_gb=64,
            gpu_count=0,
        )

        workers = ResourceDetector.calculate_optimal_worker_count(local_resources)

        # Should be ~75% of CPU cores, capped at 32
        self.assertGreater(workers, 0)
        self.assertLessEqual(workers, 16)
        self.assertLessEqual(workers, 32)

    def test_calculate_optimal_worker_count_with_workload(self):
        """Test worker count with workload info."""
        from data_juicer.core.executor.partition_size_optimizer import (
            LocalResources,
            ResourceDetector,
        )

        local_resources = LocalResources(
            cpu_cores=8,
            available_memory_gb=16,
            total_memory_gb=32,
            gpu_count=0,
        )

        # Few partitions - should reduce workers
        workers = ResourceDetector.calculate_optimal_worker_count(
            local_resources,
            partition_size=10000,
            total_samples=20000,  # ~2 partitions
        )

        self.assertGreater(workers, 0)
        self.assertLessEqual(workers, 8)

    # ==================== Dataset Characteristics Analysis Tests ====================

    def test_text_keys_configuration_controls_characteristics(self):
        from datasets import Dataset
        from data_juicer.core.executor.partition_size_optimizer import ModalityType, PartitionSizeOptimizer

        rows = [
            {'body': {'content': 'abc'}, 'text': 'ignored', 'images': ['image.jpg']},
            {'body': {'content': 'abcde'}, 'text': 'ignored', 'images': ['image.jpg']},
        ]
        dataset = Dataset.from_list(rows)
        for keys in ('body.content', ['body.content'], ['body.content', 'text'], []):
            with self.subTest(text_keys=keys):
                cfg = Namespace(text_keys=keys)
                characteristics = PartitionSizeOptimizer(cfg).analyze_dataset_characteristics(dataset)
                self.assertEqual(characteristics.avg_text_length, 4 if keys else 0)
                self.assertEqual(characteristics.primary_modality,
                                 ModalityType.MULTIMODAL if keys else ModalityType.IMAGE)

    def test_analyze_dataset_characteristics_text(self):
        """Test dataset analysis for text data."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)

        samples = [
            {"text": "Short text", "images": [], "audios": [], "videos": []},
            {"text": "A longer piece of text that has more characters", "images": [], "audios": [], "videos": []},
            {"text": "Medium length text here", "images": [], "audios": [], "videos": []},
        ]
        dataset = MockDataset(samples, total_count=1000)

        characteristics = optimizer.analyze_dataset_characteristics(dataset)

        self.assertEqual(characteristics.primary_modality, ModalityType.TEXT)
        self.assertGreater(characteristics.avg_text_length, 0)
        self.assertEqual(characteristics.avg_images_per_sample, 0)
        self.assertEqual(characteristics.total_samples, 1000)

    def test_analyze_dataset_characteristics_multimodal(self):
        """Test dataset analysis for multimodal data."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)

        samples = [
            {"text": "Caption 1", "images": ["img1.jpg"], "audios": [], "videos": []},
            {"text": "Caption 2", "images": ["img2.jpg", "img3.jpg"], "audios": [], "videos": []},
            {"text": "Caption 3", "images": ["img4.jpg"], "audios": [], "videos": []},
        ]
        dataset = MockDataset(samples, total_count=500)

        characteristics = optimizer.analyze_dataset_characteristics(dataset)

        self.assertEqual(characteristics.primary_modality, ModalityType.MULTIMODAL)
        self.assertGreater(characteristics.avg_images_per_sample, 0)

    def test_analyze_dataset_characteristics_small_dataset(self):
        """Test analysis with very small dataset."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)

        samples = [{"text": "Single sample", "images": [], "audios": [], "videos": []}]
        dataset = MockDataset(samples, total_count=1)

        characteristics = optimizer.analyze_dataset_characteristics(dataset)

        self.assertEqual(characteristics.total_samples, 1)
        self.assertEqual(characteristics.sample_size_analyzed, 1)

    # ==================== Processing Complexity Tests ====================

    def test_analyze_processing_complexity_simple(self):
        """Test complexity analysis with simple operations."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)

        pipeline = [
            {"text_length_filter": {"min_len": 10}},
            {"whitespace_normalization_mapper": {}},
        ]

        complexity = optimizer.analyze_processing_complexity(pipeline)

        self.assertGreaterEqual(complexity, 1.0)

    def test_analyze_processing_complexity_with_embeddings(self):
        """Test complexity analysis with high-complexity operations."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)

        pipeline = [
            {"text_embedding_mapper": {"model": "bert"}},
            {"document_similarity_deduplicator": {}},
        ]

        complexity = optimizer.analyze_processing_complexity(pipeline)

        # High complexity operations should increase the score
        self.assertGreater(complexity, 1.0)

    def test_analyze_processing_complexity_empty_pipeline(self):
        """Test complexity analysis with empty pipeline."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)

        complexity = optimizer.analyze_processing_complexity([])

        self.assertEqual(complexity, 1.0)  # Base complexity

    # ==================== Optimal Partition Size Tests ====================

    def test_get_optimal_partition_size_text(self):
        """Test optimal partition size for text data."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)

        samples = [{"text": "x" * 500, "images": [], "audios": [], "videos": []} for _ in range(100)]
        dataset = MockDataset(samples, total_count=10000)
        pipeline = [{"text_length_filter": {}}]

        optimal_size, max_size_mb = optimizer.get_optimal_partition_size(dataset, pipeline)

        self.assertGreater(optimal_size, 0)
        self.assertGreater(max_size_mb, 0)
        self.assertLessEqual(max_size_mb, 512)  # Should not exceed max

    def test_get_partition_recommendations(self):
        """Test getting full partition recommendations."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)

        samples = [{"text": "Sample text", "images": [], "audios": [], "videos": []} for _ in range(50)]
        dataset = MockDataset(samples, total_count=5000)
        pipeline = [{"text_length_filter": {}}]

        recommendations = optimizer.get_partition_recommendations(dataset, pipeline)

        self.assertIn("recommended_partition_size", recommendations)
        self.assertIn("recommended_max_size_mb", recommendations)
        self.assertIn("recommended_worker_count", recommendations)
        self.assertIn("primary_modality", recommendations)
        self.assertIn("data_characteristics", recommendations)
        self.assertIn("resource_analysis", recommendations)
        self.assertIn("reasoning", recommendations)
        self.assertIn("modality_configs", recommendations)
        for config in recommendations["modality_configs"].values():
            self.assertEqual(set(config), {"default_size", "max_size"})

    # ==================== auto_configure_resources Tests ====================

    def test_auto_configure_resources(self):
        """Test the main auto_configure_resources function."""
        from data_juicer.core.executor.partition_size_optimizer import auto_configure_resources

        samples = [{"text": "Test sample", "images": [], "audios": [], "videos": []} for _ in range(20)]
        dataset = MockDataset(samples, total_count=2000)
        pipeline = [{"text_length_filter": {"min_len": 5}}]

        recommendations = auto_configure_resources(self.cfg, dataset, pipeline)

        self.assertIsInstance(recommendations, dict)
        self.assertIn("recommended_partition_size", recommendations)
        self.assertIn("recommended_max_size_mb", recommendations)
        self.assertIn("recommended_worker_count", recommendations)

    # ==================== Modality Config Tests ====================

    def test_modality_configs_exist(self):
        """Test that all modality configs are defined."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        for modality in ModalityType:
            self.assertIn(modality, PartitionSizeOptimizer.MODALITY_CONFIGS)

    def test_modality_configs_only_contain_runtime_bounds(self):
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        for modality, config in PartitionSizeOptimizer.MODALITY_CONFIGS.items():
            self.assertEqual(
                set(vars(config)),
                {"default_partition_size", "max_partition_size"},
                modality.value,
            )
            self.assertIsNotNone(config.default_partition_size)
            self.assertIsNotNone(config.max_partition_size)
            self.assertGreater(config.default_partition_size, 0)
            self.assertGreater(config.max_partition_size, config.default_partition_size)

    def test_heavier_modalities_have_lower_sample_count_bounds(self):
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        configs = PartitionSizeOptimizer.MODALITY_CONFIGS

        self.assertGreater(
            configs[ModalityType.TEXT].max_partition_size,
            configs[ModalityType.IMAGE].max_partition_size,
        )
        self.assertGreater(
            configs[ModalityType.IMAGE].max_partition_size,
            configs[ModalityType.VIDEO].max_partition_size,
        )

    # ==================== Edge Cases ====================

    def test_dataset_with_unknown_count(self):
        """Test handling of dataset where count() fails."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)

        class BrokenDataset:
            def count(self):
                raise Exception("Cannot count")

            def get(self, n):
                return [{"text": "sample"}]

        dataset = BrokenDataset()

        # Should not raise, should use fallback
        characteristics = optimizer.analyze_dataset_characteristics(dataset)
        self.assertIsNotNone(characteristics)

    def test_estimate_sample_size_mb(self):
        """Test sample size estimation returns positive value."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)

        sample = {"text": "sample text", "images": [], "audios": [], "videos": []}
        size = optimizer.estimate_sample_size_mb(sample)

        # Should return a positive size in MB
        self.assertGreater(size, 0)
        self.assertIsInstance(size, float)

    def test_estimate_sample_size_deep_calculation(self):
        """Test that sample size estimation uses deep calculation for nested content."""
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        optimizer = PartitionSizeOptimizer(self.cfg)

        # Small sample with short text
        small_sample = {"text": "Hello", "id": 1}

        # Large sample with long text and nested metadata
        large_sample = {
            "text": "A" * 10000,  # 10KB of text
            "id": 2,
            "meta": {
                "source": "test",
                "tags": ["tag1", "tag2", "tag3"],
                "nested": {"deep": "value" * 100}
            }
        }

        small_size = optimizer.estimate_sample_size_mb(small_sample)
        large_size = optimizer.estimate_sample_size_mb(large_sample)

        # Deep sizing should show large sample is significantly bigger
        self.assertGreater(large_size, small_size)
        # Large sample should be at least 10x bigger due to 10KB text
        self.assertGreater(large_size, small_size * 5)

    # ==================== Regression Tests for Edge Cases ====================

    def test_analyze_processing_complexity_instantiated_ops(self):
        """Test complexity scoring supports instantiated OP objects and mocks."""
        from types import SimpleNamespace
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        class VisionModelOp:
            pass

        optimizer = PartitionSizeOptimizer(self.cfg)
        mock_op = MagicMock()
        mock_op._name = "text_embedding_mapper"
        pipeline = [
            SimpleNamespace(_name="text_length_filter"),
            SimpleNamespace(_name="whitespace_normalization"),
            mock_op,
            VisionModelOp(),
        ]

        complexity = optimizer.analyze_processing_complexity(pipeline)
        # 2 high (0.3 each) + 1 medium (0.2) + 1 low (0.1) = 1.9
        self.assertAlmostEqual(complexity, 1.9)

    def test_analyze_processing_complexity_fused_ops_and_empty_dicts(self):
        """Test complexity scoring unwraps fused wrappers and ignores empty entries."""
        from types import SimpleNamespace
        from data_juicer.core.executor.partition_size_optimizer import PartitionSizeOptimizer

        class GeneralFusedOP:
            def __init__(self, fused_ops):
                self._name = "general_fused_op"
                self.fused_ops = fused_ops

        class FusedSequentialBatchOp:
            def __init__(self, _ops=None, _fused_ops_input=None, op_specs=None):
                self._name = "fused_sequential_batch_op"
                self._ops = _ops
                self._fused_ops_input = _fused_ops_input
                self.op_specs = op_specs

        class HelperMapperOp:
            def __init__(self):
                self._name = "video_optical_flow_mapper"
                self.fused_ops = [SimpleNamespace(_name="video_extract_frames_mapper")]

        optimizer = PartitionSizeOptimizer(self.cfg)
        fused_filter = SimpleNamespace(
            _name="fused_filter",
            fused_filters=[
                SimpleNamespace(_name="text_length_filter"),
                SimpleNamespace(_name="image_embedding_filter"),
            ],
        )
        fused_seq_input = FusedSequentialBatchOp(_fused_ops_input=[SimpleNamespace(_name="clean_text")])
        fused_seq_ops = FusedSequentialBatchOp(_ops=[SimpleNamespace(_name="document_deduplicator")])
        fused_seq_specs = FusedSequentialBatchOp(
            op_specs=[{"class_name": "audio_tagging_mapper"}, {"name": "text_normalizer"}]
        )
        general_fused = GeneralFusedOP(
            fused_ops=[SimpleNamespace(_name="neural_scorer"), SimpleNamespace(_name="foo_filter")]
        )
        helper_mapper = HelperMapperOp()
        pipeline = [
            fused_filter,
            fused_seq_input,
            fused_seq_ops,
            fused_seq_specs,
            general_fused,
            helper_mapper,
            {},
            None,
        ]

        complexity = optimizer.analyze_processing_complexity(pipeline)
        # high: image_embedding_filter, audio_tagging_mapper, neural_scorer (3 * 0.3 = 0.9)
        # med: text_length_filter, document_deduplicator, foo_filter, video_optical_flow_mapper (4 * 0.2 = 0.8)
        # low: clean_text, text_normalizer (2 * 0.1 = 0.2)
        self.assertAlmostEqual(complexity, 2.9)

    def test_analyze_dataset_characteristics_sparse_null_media_and_text(self):
        """Test sparse/null media and mixed-type text values do not crash analysis."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)
        samples = [
            {"text": None, "images": None, "audios": None, "videos": None},
            {"text": ["hello", None, 123, "world"], "images": "img1.jpg", "audios": "", "videos": None},
            {"text": [None, ""], "images": ["a.jpg", None], "audios": [], "videos": []},
        ]
        dataset = MockDataset(samples, total_count=3)

        characteristics = optimizer.analyze_dataset_characteristics(dataset)
        self.assertAlmostEqual(characteristics.avg_text_length, 10 / 3)
        self.assertAlmostEqual(characteristics.avg_images_per_sample, 2 / 3)
        self.assertEqual(characteristics.avg_audio_per_sample, 0.0)
        self.assertEqual(characteristics.avg_video_per_sample, 0.0)
        # Row 0: TEXT (default), Row 1: MULTIMODAL, Row 2: IMAGE
        self.assertEqual(optimizer.detect_modality(samples[2]), ModalityType.IMAGE)

    def test_calculate_target_partition_mb_none_and_dict_config(self):
        """Test target_size_mb=None falls back to dynamic sizing and dict configs work."""
        from data_juicer.core.executor.partition_size_optimizer import (
            DataCharacteristics,
            LocalResources,
            ModalityType,
            PartitionSizeOptimizer,
        )

        local_resources = LocalResources(
            cpu_cores=8,
            available_memory_gb=32.0,
            total_memory_gb=64.0,
            gpu_count=0,
        )
        characteristics = DataCharacteristics(
            primary_modality=ModalityType.TEXT,
            modality_distribution={ModalityType.TEXT: 100},
            avg_text_length=500.0,
            avg_images_per_sample=0.0,
            avg_audio_per_sample=0.0,
            avg_video_per_sample=0.0,
            total_samples=100,
            sample_size_analyzed=100,
            memory_per_sample_mb=0.002,
            processing_complexity_score=1.0,
            data_skew_factor=0.0,
        )

        self.cfg.partition = Namespace(target_size_mb=None)
        optimizer_none = PartitionSizeOptimizer(self.cfg)
        self.assertEqual(optimizer_none.calculate_target_partition_mb(32.0), 64)
        self.assertGreater(
            optimizer_none.calculate_resource_aware_partition_size(characteristics, local_resources, None, 1.0), 0
        )
        self.assertGreater(
            optimizer_none.calculate_optimal_max_size_mb(characteristics, local_resources, None, 1.0), 0
        )

        self.cfg.partition = {"target_size_mb": 512}
        self.assertEqual(PartitionSizeOptimizer(self.cfg).calculate_target_partition_mb(32.0), 512)

        self.cfg.partition = {"target_size_mb": None}
        self.assertEqual(PartitionSizeOptimizer(self.cfg).calculate_target_partition_mb(32.0), 64)

        dict_cfg = {"partition": {"target_size_mb": 192}}
        self.assertEqual(PartitionSizeOptimizer(dict_cfg).calculate_target_partition_mb(32.0), 192)

    def test_detect_local_resources_cpu_count_none_fallback(self):
        """Test cpu_count() returning None falls back to 1 core."""
        from data_juicer.core.executor.partition_size_optimizer import ResourceDetector

        with patch("psutil.cpu_count", return_value=None):
            resources = ResourceDetector.detect_local_resources()

        self.assertEqual(resources.cpu_cores, 1)
        self.assertEqual(ResourceDetector.calculate_optimal_worker_count(resources), 1)

    def test_cluster_memory_edge_cases_and_worker_reasoning(self):
        """Test cluster memory guardrails and effective core count in reasoning."""
        from data_juicer.core.executor.partition_size_optimizer import (
            ClusterResources,
            DataCharacteristics,
            LocalResources,
            ModalityType,
            PartitionSizeOptimizer,
        )

        optimizer = PartitionSizeOptimizer(self.cfg)
        local = LocalResources(
            cpu_cores=8,
            available_memory_gb=32.0,
            total_memory_gb=64.0,
            gpu_count=0,
        )
        cluster_pos = ClusterResources(
            num_nodes=2,
            total_cpu_cores=192,
            total_memory_gb=64.0,
            available_cpu_cores=192,
            available_memory_gb=16.0,
            gpu_resources={},
        )
        self.assertEqual(optimizer._get_available_memory(local, cluster_pos), 16.0)

        characteristics = DataCharacteristics(
            primary_modality=ModalityType.IMAGE,
            modality_distribution={ModalityType.IMAGE: 100},
            avg_text_length=0.0,
            avg_images_per_sample=1.0,
            avg_audio_per_sample=0.0,
            avg_video_per_sample=0.0,
            total_samples=100,
            sample_size_analyzed=100,
            memory_per_sample_mb=1.0,
            processing_complexity_score=1.0,
            data_skew_factor=0.0,
        )
        for bad_mem in (0.0, -1.0):
            with self.subTest(cluster_available_memory_gb=bad_mem):
                cluster_bad = ClusterResources(
                    num_nodes=2,
                    total_cpu_cores=192,
                    total_memory_gb=64.0,
                    available_cpu_cores=192,
                    available_memory_gb=bad_mem,
                    gpu_resources={},
                )
                self.assertEqual(optimizer._get_available_memory(local, cluster_bad), 32.0)
                self.assertGreater(
                    optimizer.calculate_resource_aware_partition_size(characteristics, local, cluster_bad, 1.0), 0
                )
                self.assertGreater(optimizer.calculate_optimal_max_size_mb(characteristics, local, cluster_bad, 1.0), 0)

        dataset = MockDataset([{"text": "sample", "images": [], "audios": [], "videos": []}], total_count=100)
        with (
            patch.object(optimizer.resource_detector, "detect_local_resources", return_value=local),
            patch.object(optimizer.resource_detector, "detect_ray_cluster", return_value=cluster_pos),
        ):
            rec_cluster = optimizer.get_partition_recommendations(dataset, [])
        self.assertIn("192 available cores", rec_cluster["reasoning"]["worker_count"])

        with (
            patch.object(optimizer.resource_detector, "detect_local_resources", return_value=local),
            patch.object(optimizer.resource_detector, "detect_ray_cluster", return_value=None),
        ):
            rec_local = optimizer.get_partition_recommendations(dataset, [])
        self.assertIn("8 available cores", rec_local["reasoning"]["worker_count"])


class ModalityTypeEnumTest(DataJuicerTestCaseBase):
    """Tests for ModalityType enum."""

    def test_modality_values(self):
        """Test that all modalities have correct string values."""
        from data_juicer.core.executor.partition_size_optimizer import ModalityType

        self.assertEqual(ModalityType.TEXT.value, "text")
        self.assertEqual(ModalityType.IMAGE.value, "image")
        self.assertEqual(ModalityType.AUDIO.value, "audio")
        self.assertEqual(ModalityType.VIDEO.value, "video")
        self.assertEqual(ModalityType.MULTIMODAL.value, "multimodal")


if __name__ == '__main__':
    unittest.main()
