"""Verify the pinned Cadence source without importing it or using the network."""
import argparse
from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
VERSION = "0.110.1"
MANIFEST_SHA256 = "a881997044ae53e5a9b10ddbf505085e3c411998f5ac9377e5a94902ea9f7221"
SDIST_SHA256 = "131b0d90b8be4b342822310e58c36592197d0dd04f0e1956de1029d32394440a"
WHEEL_SHA256 = "347aef230229331f983501643e4d58832d351a643cde32f63ff9b338d5c15269"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(expected, actual, label):
    if actual != expected:
        differing = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
        raise ValueError(f"{label} mismatch in {', '.join(differing)}")
    print(f"Verified {len(expected)} {label} files.")


def verify_tree():
    manifest = ROOT / "manifest.json"
    if digest(manifest) != MANIFEST_SHA256:
        raise ValueError("Modified Cadence integrity manifest")
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    tree = ROOT / "cadence-net"
    if tree.is_symlink() or not tree.is_dir():
        raise ValueError("Expected a local source directory")
    actual = {}
    for item in tree.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"Unexpected symbolic link {item.relative_to(tree)}")
        if item.is_file():
            actual[item.relative_to(tree).as_posix()] = digest(item)
    compare(expected, actual, "vendored source and metadata")
    return expected


def verify_sdist(path, expected):
    if digest(path) != SDIST_SHA256:
        raise ValueError("Source archive differs from PyPI")
    prefix = f"cadence_net-{VERSION}/"
    actual = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = member.name.removeprefix(prefix)
            if member.isfile() and (name.startswith("src/") or name in expected):
                actual[name] = sha256(archive.extractfile(member).read()).hexdigest()
    compare(expected, actual, "source distribution")


def verify_wheel(path, runtime):
    if digest(path) != WHEEL_SHA256:
        raise ValueError("Wheel differs from the published PyPI build")
    with ZipFile(path) as wheel:
        actual = {p: sha256(wheel.read(p)).hexdigest() for p in wheel.namelist()
                  if p.startswith("cadence/") and not p.endswith("/")}
    compare(runtime, actual, "wheel package")


def verify_installation(runtime):
    installed = distribution("cadence-net")
    if installed.version != VERSION:
        raise ValueError(f"Expected cadence-net {VERSION}, found {installed.version}")
    actual = {str(p): digest(installed.locate_file(p)) for p in installed.files or ()
              if str(p).startswith("cadence/") and "__pycache__" not in p.parts}
    compare(runtime, actual, "installed package")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true", help="Compare the installed wheel's package files")
    parser.add_argument("--sdist", type=Path, help="Check an existing official PyPI source archive")
    parser.add_argument("--wheel", type=Path, help="Check an existing wheel against the official PyPI build")
    args = parser.parse_args()
    expected = verify_tree()
    runtime = {p.removeprefix("src/"): h for p, h in expected.items() if p.startswith("src/cadence/")}
    if args.sdist:
        verify_sdist(args.sdist, expected)
    if args.wheel:
        verify_wheel(args.wheel, runtime)
    if args.installed:
        verify_installation(runtime)


if __name__ == "__main__":
    main()
