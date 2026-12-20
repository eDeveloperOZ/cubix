"""Offline release checks for a Git checkout. No simulator or MLX required."""
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1]
os.chdir(root)
tracked = set(subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")) - {""}
forbidden = re.compile(
    rb"/(?:Users|home)/[a-zA-Z0-9_.-]+/|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"
    rb"|gh[pousr]_[a-zA-Z0-9]{36,}|github_pat_[a-zA-Z0-9_]{80,}"
)


def check_links(path, text):
    for href in re.findall(r'\]\(([^)\s]+)\)|(?:href|src)="([^"]+)"', text):
        url = urlsplit(href[0] or href[1])
        if url.scheme in ("https", "http", "mailto"):
            continue
        dest = (path.parent / unquote(url.path)).resolve() if url.path else path.resolve()
        name = dest.relative_to(root).as_posix()
        if name not in tracked and not any(f.startswith(name + "/") for f in tracked):
            raise SystemExit(f"{path}: missing tracked link {name}")
        if url.fragment and dest.suffix == ".md":
            headings = re.findall(r"^#+ +(.+)$", dest.read_text(), re.M)
            anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
            if unquote(url.fragment) not in anchors:
                raise SystemExit(f"{path}: missing heading {name}#{url.fragment}")


for name in sorted(tracked):
    path = Path(name)
    if (set(path.parts) & {".build", "runs", ".venv", ".env", ".DS_Store"}
            or path.suffix in {".dmg", ".safetensors", ".npz", ".npy", ".pem", ".parquet", ".log"}
            or path.name.startswith(".env.") or forbidden.search(path.read_bytes())):
        raise SystemExit(f"Review private or generated content in {name}")
    if path.suffix == ".md":
        check_links(path, path.read_text())
    if path.suffix in (".sh", ".command"):
        subprocess.run(["bash", "-n", name], check=True)
    if path.suffix == ".command" and not os.access(path, os.X_OK):
        raise SystemExit(f"Missing execute permission for {name}")

studio = [sys.executable, "scripts/studio.py"]
subprocess.run(studio + ["check"], check=True)
with tempfile.TemporaryDirectory() as tmp:
    plist = Path(tmp) / "Info.plist"
    subprocess.run(studio + ["plist", plist], check=True)
    subprocess.run(studio + ["verify", plist], check=True)
    data = plistlib.loads(plist.read_bytes())
    data["CFBundleVersion"] = "0"
    plist.write_bytes(plistlib.dumps(data))
    if not subprocess.run(studio + ["verify", plist], capture_output=True).returncode:
        raise SystemExit("Accepted a stale bundle")
print(f"Checked {len(tracked)} paths, local links, shell syntax and Studio identity")
