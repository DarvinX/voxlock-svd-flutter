"""Prepare Sherpa 2.0.1 model assets for the Flutter demo."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import onnx

from sherpa_graph import selective, wrap_pair

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "demo/assets/models"
CACHE = ROOT / ".model-cache"
REVISION = "040b0072f336cbfec20795ed09e3a31bc3fdc6a1"
RAW = {
    "7.49m": {
        "enroll": "106d4e2347d2ba522345f1231e98ce16ab1940d3b2265562c954aafd7b8974a6",
        "chunk": "896b7d21e7e3f39282244cc84e41e9eb1f4f6171581f90d14b1350bc1ec8aaec",
    },
    "11.34m": {
        "enroll": "2f85a5e9e8690e591355ed0ec34911943ee8aacc37b515f030aa344238502207",
        "chunk": "f85d4b4a9b8d06eae3456ae99c1c711023959fa05fbb2c791b2cc60e3dda201c",
    },
}
ROLES = ("enroll", "chunk")
OUT = {
    "7.49m": {
        "fp32": (
            "d82dc6dd0de4d5c8400b600ceb7dcb61405f3f2531a1b42b3d268ddf836bc8ea",
            "77348a52b91948bc2e5d659d05dc95d18450be844681b8a162ef33317c302626",
        ),
        "selective": (
            "c9ee93ce8ffef58a14c5f3902913d8413a58d1016d7f41cff9d5e8cf5ba25a77",
            "ae3ec28ca4d0219bf7fe72169d2d72bcd5d89ea351637f3c9437c3dc79047ad0",
        ),
    },
    "11.34m": {
        "fp32": (
            "f154c0798b720e5bbfb06ee9bb6f1986f9073a70ff22e4eeca08f40a2f455abf",
            "44e99c18232c29829bd40641e3183489328d37bfa2197502c8bd953af42b6a6c",
        ),
        "selective": (
            "37e3c9eacbd79b84df335fa7a745467ed3456633bb4281ff98bb7723a42a3731",
            "9ade9017800c895d8fa6bc03573963d01ef087c3789f9255d7a34526cc8d24a0",
        ),
    },
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def benchmark_checksum(path):
    graph = onnx.load(path, load_external_data=False)
    # Compare the entire protobuf with the original exporter's version marker.
    # Keep the actual producer version in the prepared file.
    graph.producer_version = "2.11.0"
    return hashlib.sha256(graph.SerializeToString()).hexdigest()


def verify(path, expected, allow_equivalent_export=False):
    if checksum(path) == expected:
        return True
    if allow_equivalent_export and benchmark_checksum(path) == expected:
        return False
    raise ValueError(f"Checksum mismatch for {path}. Expected {expected}.")


def fetch_seven():
    folder = CACHE / "7.49m-release"
    folder.mkdir(parents=True, exist_ok=True)
    for role in ROLES:
        path = folder / f"{role}.onnx"
        if not path.exists():
            url = f"https://huggingface.co/Hansda/VoxLock-SVD-7.49M/resolve/{REVISION}/onnx/fp32/{path.name}"
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
                download = Path(temp.name)
                try:
                    with urlopen(url, timeout=60) as response:
                        shutil.copyfileobj(response, temp)
                    temp.flush()
                    verify(download, RAW["7.49m"][role])
                    download.replace(path)
                finally:
                    download.unlink(missing_ok=True)
        verify(path, RAW["7.49m"][role])
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="7.49m", choices=tuple(RAW))
    parser.add_argument("--raw", type=Path, help="directory with raw FP32 enroll.onnx and chunk.onnx")
    args = parser.parse_args()
    model = args.model
    if model == "11.34m" and args.raw is None:
        parser.error("11.34M requires the local FP32 streaming export. See docs/models.md.")
    inputs = args.raw or fetch_seven()
    for role in ROLES:
        verify(inputs / f"{role}.onnx", RAW[model][role], model == "11.34m")
    CACHE.mkdir(exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        stage = Path(temp)
        wrap_pair(inputs, stage, model)
        prepared = []
        for role, fp32_sha, mixed_sha in zip(ROLES, OUT[model]["fp32"], OUT[model]["selective"], strict=True):
            fp32 = stage / f"voxlock_{role}.onnx"
            original = onnx.load(fp32)
            half, _ = selective(original, role)
            for item in half.metadata_props:
                if item.key == "precision":
                    item.value = "mixed-fp16"
            onnx.checker.check_model(half)
            mixed = stage / f"{role}-selective.onnx"
            onnx.save(half, mixed)
            for variant, file, expected in (("fp32", fp32, fp32_sha), ("selective", mixed, mixed_sha)):
                identical = verify(file, expected, model == "11.34m")
                name = f"{model}-{variant}-{role}.onnx"
                prepared.append((file, ASSETS / name))
                print(f"{name}  {checksum(file)}  {'exact benchmark' if identical else 'equivalent graph with current producer metadata'}")
        for file, out in prepared:
            file.replace(out)


if __name__ == "__main__":
    main()
