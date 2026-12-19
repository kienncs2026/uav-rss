"""Rebuild the release manifest from the staged Git tree, only when publishing."""

import hashlib
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SHA256SUMS.txt"


def main():
    tree = subprocess.check_output(["git", "write-tree"], cwd=ROOT, text=True).strip()
    hashes = {}
    with tempfile.TemporaryFile() as output:
        subprocess.run(
            ["git", "archive", "--format=zip", "-0", tree], cwd=ROOT, stdout=output, check=True
        )
        with zipfile.ZipFile(output) as archive:
            for item in archive.infolist():
                name = item.filename
                if item.is_dir() or name == MANIFEST:
                    continue
                with archive.open(item) as stream:
                    hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
                with (ROOT / name).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[name]:
                        raise SystemExit(f"Working copy differs from staged archive: {name}")
            inputs = json.loads(archive.read("inputs/provenance.json"))["primary_inputs"]
            for name, expected in inputs.items():
                if hashes.get(f"inputs/{name}") != expected:
                    raise SystemExit(f"Check the input and its provenance before publishing: {name}")

    lines = (f"{hashes[name]}  {name}\n" for name in sorted(hashes, key=str.casefold))
    (ROOT / MANIFEST).write_bytes("".join(lines).encode("utf-8"))
    print(f"Wrote {len(hashes)} hashes to {MANIFEST} for staged tree {tree[:12]}.")


if __name__ == "__main__":
    main()
