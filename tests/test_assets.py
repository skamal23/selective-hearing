from pathlib import Path

import pytest

from selective_hearing import assets
from selective_hearing.assets import (
    AssetIntegrityError,
    ModelAsset,
    missing_assets,
    require_assets,
    verify_asset,
)


def test_verify_asset_accepts_matching_sha256(tmp_path: Path) -> None:
    path = tmp_path / "model.bin"
    path.write_bytes(b"known model bytes")
    asset = ModelAsset(
        relative_path=Path("models/model.bin"),
        url="https://example.invalid/model.bin",
        sha256="e88b6e0d664778236e7603e9453d5414397860c0d395b150f9b98ef3aeed9f08",
    )

    verify_asset(path, asset)


def test_verify_asset_rejects_wrong_sha256(tmp_path: Path) -> None:
    path = tmp_path / "model.bin"
    path.write_bytes(b"wrong")
    asset = ModelAsset(Path("models/model.bin"), "https://example.invalid/model.bin", "00" * 32)

    with pytest.raises(AssetIntegrityError, match="SHA-256"):
        verify_asset(path, asset)


def test_verify_asset_rejects_missing_file(tmp_path: Path) -> None:
    asset = ModelAsset(Path("models/model.bin"), "https://example.invalid/model.bin", "00" * 32)

    with pytest.raises(AssetIntegrityError, match="missing"):
        verify_asset(tmp_path / "model.bin", asset)


def test_model_asset_rejects_unsafe_relative_path() -> None:
    with pytest.raises(ValueError, match="relative"):
        ModelAsset(Path("../model.bin"), "https://example.invalid/model.bin", "00" * 32)


def test_missing_assets_reports_missing_and_corrupt_files(tmp_path: Path) -> None:
    valid = ModelAsset(
        Path("models/valid.bin"),
        "https://example.invalid/valid.bin",
        "2689367b205c16ce32ed4200942b8b8b1e262dfc70d9bc9fbc77c49699a4f1df",
    )
    corrupt = ModelAsset(Path("models/corrupt.bin"), "https://example.invalid/corrupt.bin", "00" * 32)
    (tmp_path / "models").mkdir()
    (tmp_path / valid.relative_path).write_bytes(b"ok")
    (tmp_path / corrupt.relative_path).write_bytes(b"wrong")

    result = missing_assets(tmp_path, {"valid": valid, "corrupt": corrupt})

    assert result == ("corrupt",)


def test_require_assets_fails_closed_without_downloading(tmp_path: Path) -> None:
    asset = ModelAsset(Path("model.bin"), "https://example.invalid/model.bin", "00" * 32)

    with pytest.raises(AssetIntegrityError, match="bootstrap"):
        require_assets(tmp_path, {"model": asset})


def test_cli_without_names_installs_all_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def record_ensure_assets(root: Path, names=None):
        calls.append((root, names))
        return ()

    monkeypatch.setattr(assets, "ensure_assets", record_ensure_assets)

    result = assets._main(["--root", str(tmp_path)])

    assert result == 0
    assert calls == [(tmp_path.resolve(), None)]
