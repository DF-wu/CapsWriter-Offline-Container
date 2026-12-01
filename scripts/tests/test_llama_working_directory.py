"""An unavailable optional native backend must leave relative model paths usable."""
import ast
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ENGINES = Path(__file__).resolve().parents[2] / "core" / "server" / "engines"
BINDINGS = (
    ENGINES / "llama" / "llama.py",
    *(ENGINES / name / "inference" / "llama.py" for name in
      ("force_aligner_gguf", "fun_asr_gguf", "qwen_asr_gguf")),
)


class LlamaWorkingDirectoryTest(unittest.TestCase):
    def test_failed_native_bind_preserves_relative_model_path_on_retry(self):
        original_cwd = Path.cwd()
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp).resolve()
            library_dir = root / "backend" / "bin"
            library_dir.mkdir(parents=True)
            checkpoint = Path("models", "custom.gguf")
            (root / checkpoint.parent).mkdir()
            (root / checkpoint).touch()

            def fail_bind():
                self.assertEqual(Path.cwd(), library_dir)
                raise OSError("library unavailable")

            for binding in BINDINGS:
                with self.subTest(binding=binding.relative_to(ENGINES)):
                    # Each binding initializes native libraries at import time.
                    # Exercise its actual init function with the native call stubbed.
                    tree = ast.parse(binding.read_text(encoding="utf-8"))
                    tree.body = [node for node in tree.body
                                 if isinstance(node, ast.FunctionDef) and node.name == "init"]
                    namespace = {
                        "__file__": str(library_dir.parent / "llama.py"),
                        "Path": Path, "os": os, "logger": logging.getLogger(__name__),
                        "bind_llama_lib": fail_bind,
                    }
                    exec(compile(tree, str(binding), "exec"), namespace)
                    os.chdir(root)
                    original_path = os.environ["PATH"]
                    try:
                        with self.assertRaisesRegex(OSError, "library unavailable"):
                            namespace["init"]()
                        self.assertTrue(checkpoint.is_file(), f"wrong directory {Path.cwd()}")
                        self.assertEqual(os.environ["PATH"], original_path)
                    finally:
                        os.chdir(original_cwd)
