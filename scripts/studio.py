"""Generate the Studio identity, independently of the package and workspace formats."""

import hashlib
import json
from pathlib import Path
import plistlib
import re
import sys

root = Path(__file__).resolve().parents[1]
spec = json.loads((root / "Studio.json").read_text())
version, channel, build = (spec[k] for k in ("version", "channel", "build"))
if not re.fullmatch(r"\d+\.\d+\.\d+", version) or not re.fullmatch(
    r"(preview|beta)\.[1-9]\d*|stable", channel
) or not isinstance(build, int) or build <= 2:
    raise SystemExit("Check Studio.json version, channel and build")
tag = "v" + version + ("" if channel == "stable" else "-" + channel)
artifact = f"Cubix-Studio-{tag}-build{build}-arm64.dmg"
label = f"Cubix Studio {tag} (build {build})"
plist = {
    "CFBundleIdentifier": spec["bundleID"],
    "CFBundleName": "Cubix Studio",
    "CFBundleExecutable": "Cubix Studio",
    "CFBundleIconFile": "Cubix.icns",
    "CFBundlePackageType": "APPL",
    "CFBundleShortVersionString": version,
    "CFBundleVersion": str(build),
    "CubixChannel": channel,
    "CubixRelease": tag,
    "LSMinimumSystemVersion": "14.0",
    "NSHighResolutionCapable": True,
}


def fingerprint():
    digest = hashlib.sha256()
    for pattern in (
        "Studio.json", "LICENSE", "NOTICE", "docs/THIRD_PARTY.md", "docs/RELEASE.md", "pyproject.toml", "Apps/CubixStudio/*.swift",
        "Apps/CubixStudio/Brand/*.png", "Sources/*/*.swift", "viewer/*.swift",
        "viewer/prepare_editor.py", "scripts/*.*", "examples/tabletop/*.json",
        "examples/tabletop/*.xml", "examples/tabletop/assets/*.obj",
        "examples/tabletop/assets/LICENSE*", "examples/tabletop/fetch.py",
        "cubix/catalog.py", "cubix/workspace.py",
    ):
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                digest.update(str(path.relative_to(root)).encode() + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main(args):
    if args == ["artifact"]:
        print(artifact)
    elif args == ["fingerprint"]:
        print(fingerprint())
    elif args[0] == "plist":
        Path(args[1]).write_bytes(plistlib.dumps(plist))
    elif args[0] == "verify":
        actual = plistlib.loads(Path(args[1]).read_bytes())
        if any(actual.get(k) != v for k, v in plist.items()):
            raise SystemExit("Studio bundle does not match Studio.json")
        print(label)
    elif args == ["check"]:
        for name in ("README.md", "CHANGELOG.md", "docs/RELEASE.md"):
            text = (root / name).read_text()
            if label not in text:
                raise SystemExit(f"Expected {label} in {name}")
        if f"--branch {tag} " not in (root / "README.md").read_text():
            raise SystemExit("README clone tag differs from Studio.json")
        if artifact not in (root / "docs/RELEASE.md").read_text():
            raise SystemExit("Update the artifact name in docs/RELEASE.md")
        print(label)
    else:
        raise SystemExit("Use artifact, fingerprint, plist FILE, verify FILE or check")


if __name__ == "__main__":
    main(sys.argv[1:])
