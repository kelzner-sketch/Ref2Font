"""Focused regression tests for optional upscaler checkpoint loading."""

import importlib.util
import pathlib
from pathlib import Path
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:  # PyTorch is optional for the main font converter.
    torch = None


@unittest.skipIf(torch is None, "optional upscaler requires PyTorch")
class UpscalerCheckpointTests(unittest.TestCase):
    @staticmethod
    def load_module():
        source = Path(__file__).resolve().parents[1] / "flux_upscale.py"
        spec = importlib.util.spec_from_file_location("flux_upscale", source)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    def test_load_uses_network_class_and_does_not_mutate_pathlib(self):
        module = self.load_module()
        original_posix_path = pathlib.PosixPath

        class Config:
            def __init__(self, **values):
                self.values = values

        class Network:
            def __init__(self, config):
                self.config = config

            def load_state_dict(self, state, strict):
                self.state = state
                self.strict = strict

            def eval(self):
                self.evaluated = True

        state = {"weight": torch.tensor([1.0])}
        checkpoint = {"config": {}, "state_dict": state}
        with (
            patch.object(module, "_import_upscaler_classes", return_value=(Network, Config)),
            patch.object(module.torch, "load", return_value=checkpoint) as load,
        ):
            model, model_config = module.load_checkpoint(Path("model.pt"))

        self.assertIs(type(model), Network)
        self.assertIsInstance(model.config, Config)
        self.assertEqual(model.state, state)
        self.assertTrue(model.strict)
        self.assertTrue(model.evaluated)
        self.assertEqual(model_config["upscale_factor"], 4)
        self.assertTrue(load.call_args.kwargs["weights_only"])
        self.assertIs(pathlib.PosixPath, original_posix_path)

    def test_rejects_torch_without_restricted_checkpoint_loading(self):
        module = self.load_module()

        def old_torch_load(path, map_location, **kwargs):
            raise TypeError("unexpected keyword argument 'weights_only'")

        with (
            patch.object(module, "_import_upscaler_classes", return_value=(object, object)),
            patch.object(module.torch, "load", side_effect=old_torch_load),
        ):
            with self.assertRaisesRegex(RuntimeError, "weights_only checkpoint support"):
                module.load_checkpoint(Path("legacy.pt"))



if __name__ == "__main__":
    unittest.main()
