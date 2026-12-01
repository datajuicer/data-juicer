import sys
import unittest
from unittest.mock import Mock, patch

from data_juicer.utils import model_utils


class ModelCleanupTest(unittest.TestCase):
    def test_releases_models_without_importing_torch(self):
        model = Mock()
        models = {"cpu_model": model}
        with (
            patch.dict(sys.modules),
            patch.object(model_utils, "MODEL_ZOO", models),
            patch.object(model_utils, "torch", object()),
        ):
            sys.modules.pop("torch", None)
            model_utils.free_models()
            self.assertNotIn("torch", sys.modules)

        model.to.assert_called_once_with("cpu")
        self.assertEqual(models, {})

    def test_empties_cuda_cache_when_torch_is_loaded(self):
        model = Mock()
        models = {"device_model": model}
        torch = Mock()
        with (
            patch.dict(sys.modules, {"torch": torch}),
            patch.object(model_utils, "MODEL_ZOO", models),
            patch.object(model_utils, "torch", torch),
        ):
            model_utils.free_models(clear_model_zoo=False)

        model.to.assert_called_once_with("cpu")
        torch.cuda.empty_cache.assert_called_once_with()
        self.assertEqual(models, {"device_model": model})
