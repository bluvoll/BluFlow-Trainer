"""Tests for guarded root-folder dataset subfolder discovery."""

from __future__ import annotations

from pathlib import Path
import pytest

from trainer.ui_core.dataset_discovery import (
    format_subfolder_scan_summary,
    merge_discovered_paths,
    scan_dataset_subfolders,
)


def _touch(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_scan_filters_empty_hidden_non_image_keymask_and_nested_dirs(tmp_path: Path):
    root = tmp_path / "datasets_root"
    root.mkdir()

    # Valid image folders (out-of-order names to verify natural sorting)
    _touch(root / "10_character" / "a.png")
    _touch(root / "10_character" / "b.JPG")
    _touch(root / "2_style" / "x.webp")
    # Nested masks subfolder inside valid dataset must NOT be returned
    _touch(root / "2_style" / "masks" / "x.png")

    # Valid latent-only folder (images deleted after caching)
    _touch(root / "3_cached_moss" / "sample_1024x1024_trainer.safetensors")
    _touch(root / "4_cached_anima" / "clip_0832x1216_anima_trainer.safetensors")

    # Folders that MUST be skipped by guardrails
    (root / "empty_dir").mkdir()
    _touch(root / "notes_only" / "readme.txt")
    _touch(root / "notes_only" / "meta.json")
    _touch(root / "keymasks_only" / "img.keymask.red hair.png")
    _touch(root / "random_weights" / "model.safetensors")
    _touch(root / ".hidden_set" / "secret.png")
    _touch(root / "__pycache__" / "foo.png")
    # Plain file directly in root is not a subfolder
    _touch(root / "loose_root_img.png")

    scan = scan_dataset_subfolders(root)
    names = [item["name"] for item in scan["folders"]]
    assert names == ["2_style", "3_cached_moss", "4_cached_anima", "10_character"]
    assert scan["folders"][0]["images"] == 1
    assert scan["folders"][0]["latents"] == 0
    assert scan["folders"][1]["images"] == 0
    assert scan["folders"][1]["latents"] == 1
    assert scan["folders"][2]["latents"] == 1
    assert scan["folders"][3]["images"] == 2
    assert scan["root_images"] == 1
    assert scan["truncated"] is False

    skipped_by_name = {item["name"]: item["reason"] for item in scan["skipped"]}
    assert skipped_by_name["empty_dir"] == "no_images"
    assert skipped_by_name["notes_only"] == "no_images"
    assert skipped_by_name["keymasks_only"] == "no_images"
    assert skipped_by_name["random_weights"] == "no_images"
    assert skipped_by_name[".hidden_set"] == "hidden"
    assert skipped_by_name["__pycache__"] == "hidden"


def test_scan_max_folders_cap_and_summary(tmp_path: Path):
    root = tmp_path / "huge"
    for i in range(6):
        _touch(root / f"sub_{i}" / "img.png")

    scan = scan_dataset_subfolders(root, max_folders=3)
    assert len(scan["folders"]) == 3
    assert scan["truncated"] is True
    assert scan["total_matching"] == 6

    summary = format_subfolder_scan_summary(scan, added_count=3, duplicate_count=0)
    assert "Added 3 dataset folders" in summary
    assert "capped at 3 of 6" in summary


def test_scan_no_subfolders_hints_when_root_itself_has_images(tmp_path: Path):
    root = tmp_path / "single_dataset"
    _touch(root / "01.png")
    _touch(root / "02.jpg")
    (root / "empty_child").mkdir()

    scan = scan_dataset_subfolders(root)
    assert scan["folders"] == []
    assert scan["root_images"] == 2

    summary = format_subfolder_scan_summary(scan, added_count=0, duplicate_count=0)
    assert "contains 2 images" in summary
    assert "add it directly" in summary


def test_merge_discovered_paths_deduplicates(tmp_path: Path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    c = tmp_path / "c"
    for p in (a, b, c):
        _touch(p / "0.png")

    scan = scan_dataset_subfolders(tmp_path)
    added, dupes = merge_discovered_paths([str(a), str(b) + "/"], scan["folders"])
    assert dupes == 2
    assert [item["name"] for item in added] == ["c"]


def test_scan_invalid_paths(tmp_path: Path):
    with pytest.raises(ValueError):
        scan_dataset_subfolders("")
    with pytest.raises(FileNotFoundError):
        scan_dataset_subfolders(tmp_path / "does_not_exist")
    f = _touch(tmp_path / "file.png")
    with pytest.raises(ValueError):
        scan_dataset_subfolders(f)


def test_electron_backend_rpc_scan_subfolders(tmp_path: Path):
    from trainer.electron_backend.__main__ import Server

    _touch(tmp_path / "set_a" / "0.png")
    (tmp_path / "empty").mkdir()

    class _DummySession:
        busy = False

        def close(self):
            pass

    server = Server(_DummySession(), lambda _msg: None)
    result = server.handle(
        {"method": "dataset.scanSubfolders", "params": {"path": str(tmp_path)}}
    )
    assert [f["name"] for f in result["folders"]] == ["set_a"]
    assert any(s["name"] == "empty" and s["reason"] == "no_images" for s in result["skipped"])


def test_qt_subset_editor_and_simple_mode_import_subfolders(tmp_path: Path):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    from trainer.gui.fields import SubsetEditor
    from trainer.gui.simple_mode import SimpleModeWidget

    _touch(tmp_path / "set_1" / "a.png")
    _touch(tmp_path / "set_2" / "b.jpg")
    (tmp_path / "empty").mkdir()

    ed = SubsetEditor()
    res1 = ed.import_subfolders(str(tmp_path))
    assert res1["added"] == 2
    assert [row["path"] for row in ed.get()] == [str(tmp_path / "set_1"), str(tmp_path / "set_2")]
    # Re-importing deduplicates cleanly
    res2 = ed.import_subfolders(str(tmp_path))
    assert res2["added"] == 0
    assert res2["duplicates"] == 2

    simple = SimpleModeWidget()
    simple._sync_datasets_table([])
    sres = simple.import_subfolders(str(tmp_path))
    assert sres["added"] == 2
    assert [row["path"] for row in simple._read_datasets_table()] == [
        str(tmp_path / "set_1"),
        str(tmp_path / "set_2"),
    ]
    assert "skipped 1 without images" in sres["summary"]
    _ = app
