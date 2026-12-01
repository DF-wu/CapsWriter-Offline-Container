"""Exercise cleanup around operator mounts in the recognition model volume."""

import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from docker.server import asset_files, model_volume


@unittest.skipUnless(hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"), "POSIX model volume")
class ModelMountTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(work.name)
        self.root = Path("models")
        self.family = self.root / "Qwen3-ASR"
        self.target = self.family / ".Qwen3-ASR-1.7B.capswriter-staging-interrupted"
        self.weights = self.target / "old.gguf"
        self.operator_file = self.target / "recording notes" / "readme.txt"
        self.operator_file.parent.mkdir(parents=True)
        self.operator_file.write_bytes(b"operator notes")
        self.weights.write_bytes(b"old model")

    def mountinfo(self, *mounts):
        records = []
        for index, mount in enumerate(mounts, start=10):
            path = os.fsencode(mount.absolute()).replace(b" ", b"\\040")
            records.append(b"%d 1 0:10 / %s rw - ext4 /dev/fixture rw\n" % (index, path))
        return patch.object(asset_files, "open", create=True,
                            side_effect=lambda *args: io.BytesIO(b"".join(records)))

    def test_preserve_files_when_removing_a_mounted_path_ancestor_or_descendant(self):
        for mount in (self.family, self.target, self.operator_file.parent, self.operator_file):
            with self.subTest(mount=mount), self.mountinfo(self.root, mount):
                with self.assertRaises(ValueError) as error:
                    model_volume.remove_model_path(self.target)
                self.assertIn(str(mount.absolute()), str(error.exception))
                self.assertEqual(self.weights.read_bytes(), b"old model")
                self.assertEqual(self.operator_file.read_bytes(), b"operator notes")

    def test_volume_root_and_similarly_named_sibling_mount_allow_cleanup(self):
        sibling = self.family / (self.target.name + "-archive")
        sibling.mkdir()
        sibling_file = sibling / "readme.txt"
        sibling_file.write_bytes(b"keep")
        with self.mountinfo(Path("/"), self.root, sibling):
            model_volume.remove_model_path(self.target)
        self.assertFalse(self.target.exists())
        self.assertEqual(sibling_file.read_bytes(), b"keep")
