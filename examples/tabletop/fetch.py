"""Download only the stock SO-101 visual meshes. Run once before going offline."""

from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

REV = "141aea7bcac2744d92998e30268c413202a56f96"
BASE = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{REV}/Simulation/SO101/assets/"
root = Path(__file__).parent
for name, digest in json.loads((root / "meshes.json").read_text()).items():
    if Path(name).name != name or not name.endswith(".stl"):
        raise ValueError(name)
    dest = root / "assets" / name
    if dest.exists() and sha256(dest.read_bytes()).hexdigest() == digest:
        continue
    print(f"Fetching {name}")
    with urlopen(BASE + name, timeout=60) as response:
        data = response.read(8_000_000)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected mesh digest for {name}")
    dest.write_bytes(data)
