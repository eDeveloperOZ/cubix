"""Cache verified public meshes once. Recreate ignored local links after a clone."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REV = "141aea7bcac2744d92998e30268c413202a56f96"
BASE = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{REV}/Simulation/SO101/assets/"


def cache_root():
    base = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    return Path(os.getenv("CUBIX_CACHE") or base / "cubix").expanduser().resolve()


def fetch(root):
    cache = cache_root() / "assets" / "so101" / REV
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest in json.loads((root / "meshes.json").read_text()).items():
        if Path(name).name != name or not name.endswith(".stl"):
            raise ValueError(name)
        dest = root / "assets" / name
        obj = cache / name
        local = dest.is_file() and sha256(dest.read_bytes()).hexdigest() == digest
        if dest.exists() and not dest.is_symlink() and not local:
            raise ValueError(
                f"Unexpected local asset {dest}. Move it aside before setup."
            )
        if not obj.is_file() or sha256(obj.read_bytes()).hexdigest() != digest:
            if local:
                data = dest.read_bytes()
            else:
                print(f"Fetching {name}", flush=True)
                with urlopen(BASE + name, timeout=60) as response:
                    data = response.read(8_000_000)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected mesh digest for {name}")
            with NamedTemporaryFile(dir=cache, delete=False) as tmp:
                tmp.write(data)
            os.replace(tmp.name, obj)
        if dest.is_symlink() and dest.resolve() != obj:
            dest.unlink()
        if not dest.exists():
            dest.symlink_to(obj)


if __name__ == "__main__":
    fetch(Path(__file__).resolve().parent)
