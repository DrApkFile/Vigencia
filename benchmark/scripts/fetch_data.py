import hashlib
import sys
import urllib.request
from pathlib import Path

from vigencia.config import RAW_DATA_DIR
from vigencia.data_pins import PINNED_FILES, PinnedFile


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_pinned(pin: PinnedFile) -> str:
    target = RAW_DATA_DIR / pin.name
    if not target.exists():
        partial = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(pin.url, partial)
        partial.rename(target)
    actual = sha256_of(target)
    if actual != pin.sha256:
        return f"hash mismatch for {pin.name}: expected {pin.sha256}, found {actual}"
    return ""


def main() -> int:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    problems = [problem for pin in PINNED_FILES if (problem := ensure_pinned(pin))]
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print(f"{len(PINNED_FILES)} TimeQA files present and hash-checked in {RAW_DATA_DIR}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
