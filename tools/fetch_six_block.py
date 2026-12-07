"""Fetch the pinned public 11.34M source files for the optional PyTorch export."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen

CACHE = Path(__file__).resolve().parents[1] / ".model-cache"
MODEL = "Hansda/VoxLock-SVD-11.34M"
REVISION = "6ec07240630e5e4ac8562efb40e7355907e0ae36"
CODE = "ece71a250e31c13b9a02700d51f65c0b8a8eae1e"
FILES = {
    "config.json": "05fda514051af4b094dbbb47e9b37ec33b8d23192a3fb8f42e7aa6b3fde6ed8a",
    "model.safetensors": "219951a6a5898245ce5a08614fff520777abd29b8e8f1a04c01762538ec2c5ed",
}
EXPORTER_SHA = "7fb758ebeb8c53c6e4ec62910f6269fa3665b52f5cdd6641f5e86b93b829b059"


def get(url, destination, expected=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(url, timeout=90) as response, partial.open("wb") as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
        if expected:
            with partial.open("rb") as stream:
                found = hashlib.file_digest(stream, "sha256").hexdigest()
            if found != expected:
                raise ValueError(f"SHA-256 mismatch for {destination.name}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def main():
    with urlopen(f"https://huggingface.co/api/models/{MODEL}/tree/{REVISION}?recursive=true", timeout=30) as r:
        sources = json.load(r)
    names = set(FILES) | {"LICENSE", "NOTICE"}
    for item in sources:
        path = PurePosixPath(item["path"])
        if (item["type"] == "file" and path.parts[0] == "voxlock_svd" and path.suffix == ".py"
                and ".." not in path.parts):
            names.add(str(path))
    if "voxlock_svd/model.py" not in names:
        raise ValueError("The pinned model loader is missing.")
    for name in sorted(names):
        get(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{quote(name)}",
            CACHE / "pytorch-11.34m" / name, FILES.get(name))
    get(f"https://raw.githubusercontent.com/arbazsiddiqui/voxlock/{CODE}/export_onnx.py",
        CACHE / "upstream-export_onnx.py", EXPORTER_SHA)
    print("Pinned 11.34M sources are ready under .model-cache/.")


if __name__ == "__main__":
    main()
