import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from hatchling.builders.wheel import WheelBuilder

spec = importlib.util.spec_from_file_location(
    "native_build_hook", Path(__file__).resolve().parents[2] / "hatch_build.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class NativeWheelBuildTest(unittest.TestCase):
    def test_wheel_includes_only_current_extension_outputs_and_infers_tag(self):
        with tempfile.TemporaryDirectory() as root:
            extensions = [
                str(Path(root) / "data_juicer/ops/deduplicator/minhash.cpython-310-x86_64-linux-gnu.so"),
                str(Path(root) / "data_juicer/ops/deduplicator/tokenize.cpython-310-x86_64-linux-gnu.so"),
            ]
            hook = module.CustomBuildHook(root, {}, None, None, "dist", "wheel")
            build_data = {"pure_python": True, "infer_tag": False, "force_include": {}}
            with (
                patch.object(module.sys, "platform", "linux"),
                patch.object(hook, "_build_extensions", return_value=extensions) as compile_extensions,
            ):
                hook.initialize("standard", build_data)
            compile_extensions.assert_called_once_with()
            self.assertFalse(build_data["pure_python"])
            self.assertTrue(build_data["infer_tag"])
            self.assertEqual(
                build_data["force_include"],
                {path: Path(path).relative_to(root).as_posix() for path in extensions},
            )

    def test_wheel_archive_overrides_gitignore_without_including_stale_extensions(self):
        with tempfile.TemporaryDirectory() as root:
            package = Path(root) / "data_juicer/ops/deduplicator"
            package.mkdir(parents=True)
            (Path(root) / "data_juicer/__init__.py").write_text("")
            (Path(root) / ".gitignore").write_text("*.so\n")
            extensions = [package / "minhash.current.so", package / "tokenize.current.so"]
            for path in (*extensions, package / "minhash.stale.so"):
                path.write_bytes(b"native-test-fixture")
            builder = WheelBuilder(
                root,
                config={
                    "project": {"name": "native-test", "version": "1.0"},
                    "tool": {"hatch": {"build": {"targets": {"wheel": {"packages": ["data_juicer"]}}}}},
                },
            )
            hook = module.CustomBuildHook(root, {}, builder.config, builder.metadata, "dist", "wheel")
            with (
                patch.object(module.sys, "platform", "linux"),
                patch.object(hook, "_build_extensions", return_value=[str(path) for path in extensions]),
                patch.object(builder, "get_build_hooks", return_value={"custom": hook}),
            ):
                wheel = next(builder.build())
            with ZipFile(wheel) as archive:
                for path in extensions:
                    self.assertIn(path.relative_to(root).as_posix(), archive.namelist())
                self.assertNotIn("data_juicer/ops/deduplicator/minhash.stale.so", archive.namelist())
                metadata = archive.read("native_test-1.0.dist-info/WHEEL").decode()
                self.assertIn("Root-Is-Purelib: false", metadata)
                self.assertNotIn("py3-none-any", metadata)

    def test_sdist_does_not_compile_or_include_native_outputs(self):
        hook = module.CustomBuildHook("/project", {}, None, None, "dist", "sdist")
        build_data = {"force_include": {}}
        with patch.object(hook, "_build_extensions") as compile_extensions:
            hook.initialize("standard", build_data)
        compile_extensions.assert_not_called()
        self.assertEqual(build_data, {"force_include": {}})

    def test_macos_preserves_existing_non_native_build(self):
        hook = module.CustomBuildHook("/project", {}, None, None, "dist", "wheel")
        build_data = {"pure_python": True, "infer_tag": False, "force_include": {}}
        with (
            patch.object(module.sys, "platform", "darwin"),
            patch.object(hook, "_build_extensions") as compile_extensions,
        ):
            hook.initialize("standard", build_data)
        compile_extensions.assert_not_called()
        self.assertTrue(build_data["pure_python"])
        self.assertFalse(build_data["infer_tag"])


if __name__ == "__main__":
    unittest.main()
