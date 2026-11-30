from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from fork_server.settings import SettingsStore


@unittest.skipUnless(os.name == "nt", "Windows byte-range file locks only")
class WindowsServerSettingsLockTest(unittest.TestCase):
    def test_writer_waits_when_existing_lock_byte_is_held(self) -> None:
        import msvcrt

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "settings.json"
            store = SettingsStore({
                "CAPSWRITER_SETTINGS_ENABLE": "true",
                "CAPSWRITER_SETTINGS_PATH": str(path),
                "CAPSWRITER_HTTP_API_KEY": "private-test-key",
            })
            revision = store.snapshot()["revision"]
            lock_path = path.with_suffix(".json.lock")
            lock_path.write_bytes(b"0")
            reached_lock = Event()
            locking = msvcrt.locking

            def observe_lock(fd, mode, length):
                if mode == msvcrt.LK_LOCK:
                    reached_lock.set()
                return locking(fd, mode, length)

            with ThreadPoolExecutor(max_workers=1) as executor, lock_path.open("r+b") as holder:
                locking(holder.fileno(), msvcrt.LK_NBLCK, 1)
                with patch.object(msvcrt, "locking", side_effect=observe_lock):
                    try:
                        writer = executor.submit(store.update, {"max_upload_mb": 20}, revision)
                        writer.add_done_callback(lambda _: reached_lock.set())
                        self.assertTrue(reached_lock.wait(timeout=5))
                        if writer.done():
                            writer.result()
                            self.fail("Settings writer bypassed the held lock")
                    finally:
                        locking(holder.fileno(), msvcrt.LK_UNLCK, 1)
                    writer.result(timeout=5)

            self.assertEqual(json.loads(path.read_text())["values"]["max_upload_mb"], 20)
