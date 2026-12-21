"""SHA256 manifest of the committed result files.

  python scripts/revision/make_manifest.py          # write results/SHA256SUMS
  python scripts/revision/make_manifest.py --check  # verify

Text files are hashed with LF line endings so that the manifest holds on any platform.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results" / "SHA256SUMS"
BINARY = {".gz", ".pdf", ".png"}


def digest(path):
    data = path.read_bytes()
    if path.suffix not in BINARY:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def tracked():
    try:
        out = subprocess.run(["git", "ls-files", "results"], cwd=ROOT, capture_output=True, text=True, check=True)
        names = out.stdout.split()
    except (OSError, subprocess.CalledProcessError):
        names = [p.relative_to(ROOT).as_posix() for p in (ROOT / "results").rglob("*") if p.is_file()]
    return sorted(n for n in names if n != "results/SHA256SUMS")


def main():
    if "--check" in sys.argv:
        bad = []
        lines = MANIFEST.read_text().splitlines()
        for line in lines:
            h, name = line.split("  ", 1)
            p = ROOT / name
            if not p.exists() or digest(p) != h:
                bad.append(name)
        print(f"{len(lines) - len(bad)}/{len(lines)} files match")
        for n in bad:
            print("MISMATCH", n)
        return 1 if bad else 0
    MANIFEST.write_bytes("".join(f"{digest(ROOT / n)}  {n}\n" for n in tracked()).encode())
    print("wrote", MANIFEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
