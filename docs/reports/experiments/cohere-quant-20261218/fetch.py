"""Download the experiment's pinned public assets into a scratch directory (Python 3.12)."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


for name, meta in json.loads(Path(__file__).with_name("sources.json").read_text()).items():
    path = Path(name)
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", meta["url"], "-o", temp], check=True)
    else:
        temp = path
    with temp.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {name}")
    if temp != path:
        temp.replace(path)
    if name.endswith(".tgz"):
        with tarfile.open(path) as archive:
            for member in archive:
                dest = Path(member.name)
                if member.isfile() and dest.is_file():
                    with archive.extractfile(member) as src, dest.open("rb") as current:
                        if hashlib.file_digest(src, "sha256").digest() != hashlib.file_digest(current, "sha256").digest():
                            raise ValueError(f"Existing file differs: {dest}")
                    continue
                archive.extract(member, filter="data")
    print(name, "verified")
