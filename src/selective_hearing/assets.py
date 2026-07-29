from __future__ import annotations

import argparse
import hashlib
import re
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class AssetIntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelAsset:
    relative_path: Path
    url: str
    sha256: str

    def __post_init__(self) -> None:
        if self.relative_path.is_absolute() or ".." in self.relative_path.parts:
            raise ValueError("model asset path must be a safe relative path")
        if not self.relative_path.parts:
            raise ValueError("model asset path must be a safe relative path")
        if not self.url.startswith("https://"):
            raise ValueError("model asset URL must use HTTPS")
        if not _SHA256_PATTERN.fullmatch(self.sha256):
            raise ValueError("model asset SHA-256 must contain 64 lowercase hex characters")


MODEL_ASSETS: Mapping[str, ModelAsset] = {
    "yunet": ModelAsset(
        Path("models/face_detection_yunet_2023mar.onnx"),
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
        "face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "sface": ModelAsset(
        Path("models/face_recognition_sface_2021dec.onnx"),
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/"
        "face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
    "lr_asd": ModelAsset(
        Path("checkpoints/LR-ASD/pretrain_AVA.model"),
        "https://raw.githubusercontent.com/Junhua-Liao/LR-ASD/main/"
        "weight/pretrain_AVA.model",
        "85e6c77fc981595234790d1e128ebb60352d37726b2445e0ef8891e2512fe9e3",
    ),
}


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def verify_asset(path: Path, asset: ModelAsset) -> None:
    if not path.is_file():
        raise AssetIntegrityError(f"Model asset is missing: {path}")
    actual = sha256_file(path)
    if actual != asset.sha256:
        raise AssetIntegrityError(
            f"Model asset SHA-256 mismatch for {path}: expected {asset.sha256}, got {actual}"
        )


def missing_assets(
    root: Path,
    assets: Mapping[str, ModelAsset] = MODEL_ASSETS,
) -> tuple[str, ...]:
    unavailable = []
    for name, asset in assets.items():
        try:
            verify_asset(root / asset.relative_path, asset)
        except AssetIntegrityError:
            unavailable.append(name)
    return tuple(unavailable)


def require_assets(
    root: Path,
    assets: Mapping[str, ModelAsset] = MODEL_ASSETS,
) -> tuple[Path, ...]:
    unavailable = missing_assets(root, assets)
    if unavailable:
        raise AssetIntegrityError(
            "Model assets are missing or invalid; run the bootstrap or model installer before processing: "
            + ", ".join(unavailable)
        )
    return tuple(root / asset.relative_path for asset in assets.values())


def download_asset(root: Path, asset: ModelAsset) -> Path:
    destination = root / asset.relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.", suffix=".part", dir=destination.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            with urllib.request.urlopen(asset.url) as response:
                while block := response.read(1024 * 1024):
                    output.write(block)
        verify_asset(temporary, asset)
        temporary.replace(destination)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    return destination


def ensure_assets(
    root: Path,
    names: Sequence[str] | None = None,
) -> tuple[Path, ...]:
    selected = tuple(MODEL_ASSETS) if names is None else tuple(names)
    unknown = [name for name in selected if name not in MODEL_ASSETS]
    if unknown:
        raise ValueError(f"Unknown model asset(s): {', '.join(unknown)}")
    paths = []
    for name in selected:
        asset = MODEL_ASSETS[name]
        destination = root / asset.relative_path
        try:
            verify_asset(destination, asset)
        except AssetIntegrityError:
            download_asset(root, asset)
        paths.append(destination)
    return tuple(paths)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download verified Selective Hearing models")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Library/Application Support/Selective Hearing",
    )

    def asset_name(value: str) -> str:
        if value not in MODEL_ASSETS:
            choices = ", ".join(MODEL_ASSETS)
            raise argparse.ArgumentTypeError(f"unknown model asset {value!r}; choose from {choices}")
        return value

    parser.add_argument("names", nargs="*", type=asset_name)
    args = parser.parse_args(argv)
    for path in ensure_assets(args.root.resolve(), args.names or None):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
