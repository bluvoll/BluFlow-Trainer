"""Discover valid dataset subfolders under a user-selected root directory.

Used by both desktop frontends (Electron and PySide6, Simple Mode and Expert Mode)
so picking a parent folder adds all image-bearing (or latent-cached) direct child
subfolders as datasets while skipping empty, hidden, unreadable, or non-image folders.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from ..data.cache import _ANIMA_CACHE_RE, _CACHE_RE
from ..data.dataset import IMAGE_EXTENSIONS
from ..data.masks import is_keymask
from .paths import platform_path

DEFAULT_MAX_SUBFOLDERS = 200

_IGNORED_DIR_NAMES = frozenset(
    {
        "__pycache__",
        "@eadir",
        "$recycle.bin",
        "system volume information",
    }
)

_IMAGE_EXT_SET = frozenset(ext.lower() for ext in IMAGE_EXTENSIONS)
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


def _natural_sort_key(name: str) -> tuple[tuple[int, int | str], ...]:
    parts = _NATURAL_SPLIT_RE.split(name.casefold())
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts if p)


def _norm_compare_key(path_str: str) -> str:
    norm = platform_path(path_str)
    if not norm:
        return ""
    try:
        resolved = os.path.normpath(os.path.realpath(norm))
    except OSError:
        resolved = norm
    return os.path.normcase(resolved)


def _is_hidden_or_ignored(name: str) -> bool:
    if not name or name.startswith("."):
        return True
    return name.casefold() in _IGNORED_DIR_NAMES


def _count_trainable_files(directory: str | os.PathLike[str]) -> tuple[int, int]:
    """Count direct trainable images and trainer latent caches inside ``directory``.

    Keymask sidecars (``*.keymask.*.png``) are excluded so a folder holding only
    keymasks is not mistaken for an image dataset.
    """
    images = 0
    latents = 0
    with os.scandir(directory) as it:
        for entry in it:
            try:
                if not entry.is_file(follow_symlinks=True):
                    continue
            except OSError:
                continue
            name = entry.name
            ext = os.path.splitext(name)[1].lower()
            if ext in _IMAGE_EXT_SET:
                if not is_keymask(name):
                    images += 1
            elif ext == ".safetensors" and (
                _CACHE_RE.match(name) is not None or _ANIMA_CACHE_RE.match(name) is not None
            ):
                latents += 1
    return images, latents


def scan_dataset_subfolders(
    root_path: str | Path,
    *,
    max_folders: int = DEFAULT_MAX_SUBFOLDERS,
) -> dict[str, Any]:
    """Scan immediate subfolders of ``root_path`` and return trainable dataset folders.

    Guardrails:
    - Only immediate child directories are inspected (prevents hanging on huge trees
      and avoids accidentally importing nested ``masks/`` directories inside datasets).
    - Hidden/system directories (``.*``, ``__pycache__``, etc.) are skipped.
    - Folders containing neither trainable images nor trainer latent caches are skipped.
    - Results are capped at ``max_folders`` to protect the UI if a drive root is chosen.
    """
    normalized = platform_path(str(root_path or ""))
    if not normalized:
        raise ValueError("Select a root folder to scan for dataset subfolders.")
    root = Path(normalized)
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {normalized}")
    if not root.is_dir():
        raise ValueError(f"Not a directory: {normalized}")
    if max_folders < 1:
        raise ValueError("max_folders must be at least 1")

    root_images = 0
    root_latents = 0
    try:
        root_images, root_latents = _count_trainable_files(root)
    except OSError:
        pass

    child_dirs: list[os.DirEntry[str]] = []
    skipped: list[dict[str, str]] = []
    try:
        with os.scandir(root) as it:
            entries = list(it)
    except PermissionError as exc:
        raise PermissionError(f"Cannot read folder: {normalized}") from exc

    for entry in entries:
        try:
            if not entry.is_dir(follow_symlinks=True):
                continue
        except OSError:
            skipped.append({"name": entry.name, "reason": "unreadable"})
            continue
        if _is_hidden_or_ignored(entry.name):
            skipped.append({"name": entry.name, "reason": "hidden"})
            continue
        child_dirs.append(entry)

    child_dirs.sort(key=lambda e: _natural_sort_key(e.name))

    matching: list[dict[str, Any]] = []
    for entry in child_dirs:
        try:
            img_count, lat_count = _count_trainable_files(entry.path)
        except OSError:
            skipped.append({"name": entry.name, "reason": "unreadable"})
            continue
        if img_count == 0 and lat_count == 0:
            skipped.append({"name": entry.name, "reason": "no_images"})
            continue
        matching.append(
            {
                "path": platform_path(entry.path),
                "name": entry.name,
                "images": img_count,
                "latents": lat_count,
            }
        )

    total_matching = len(matching)
    truncated = total_matching > max_folders
    folders = matching[:max_folders] if truncated else matching

    return {
        "root": normalized,
        "folders": folders,
        "skipped": skipped,
        "root_images": root_images,
        "root_latents": root_latents,
        "truncated": truncated,
        "total_matching": total_matching,
        "max_folders": max_folders,
    }


def merge_discovered_paths(
    existing_paths: list[str],
    discovered_folders: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Filter ``discovered_folders`` to those not already in ``existing_paths``.

    Returns ``(new_folders, duplicate_count)``.
    """
    seen = {
        key
        for p in existing_paths
        if (key := _norm_compare_key(p))
    }
    added: list[dict[str, Any]] = []
    duplicates = 0
    for item in discovered_folders:
        raw = str(item.get("path") or "")
        key = _norm_compare_key(raw)
        if not key:
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        added.append(item)
    return added, duplicates


def format_subfolder_scan_summary(
    scan: dict[str, Any],
    *,
    added_count: int,
    duplicate_count: int = 0,
) -> str:
    """Build a concise user-facing summary of a subfolder scan result."""
    root_name = Path(str(scan.get("root") or "")).name or str(scan.get("root") or "")
    skipped = list(scan.get("skipped") or [])
    no_images = [s["name"] for s in skipped if s.get("reason") == "no_images"]
    unreadable = [s["name"] for s in skipped if s.get("reason") == "unreadable"]
    truncated = bool(scan.get("truncated"))
    total_matching = int(scan.get("total_matching") or 0)
    max_folders = int(scan.get("max_folders") or DEFAULT_MAX_SUBFOLDERS)

    if added_count == 0:
        if duplicate_count > 0:
            return (
                f"All {duplicate_count} valid subfolder"
                f"{'' if duplicate_count == 1 else 's'} from {root_name} are already listed."
            )
        root_images = int(scan.get("root_images") or 0)
        root_latents = int(scan.get("root_latents") or 0)
        if root_images > 0 or root_latents > 0:
            count_note = (
                f"{root_images} image{'' if root_images == 1 else 's'}"
                if root_images > 0
                else f"{root_latents} cached latent{'' if root_latents == 1 else 's'}"
            )
            return (
                f"No subfolders with images found in {root_name} "
                f"(the folder itself contains {count_note} — add it directly instead)."
            )
        if no_images:
            return (
                f"No subfolders with images found in {root_name} "
                f"(skipped {len(no_images)} folder{'' if len(no_images) == 1 else 's'} without images)."
            )
        return f"No subfolders with images found in {root_name}."

    details: list[str] = []
    if no_images:
        sample = ", ".join(no_images[:3])
        if len(no_images) > 3:
            sample += f", +{len(no_images) - 3} more"
        details.append(f"skipped {len(no_images)} without images ({sample})")
    if unreadable:
        details.append(f"{len(unreadable)} unreadable")
    if duplicate_count:
        details.append(f"{duplicate_count} already listed")
    if truncated:
        details.append(f"capped at {max_folders} of {total_matching} matching folders")

    base = f"Added {added_count} dataset folder{'' if added_count == 1 else 's'} from {root_name}"
    return f"{base} ({'; '.join(details)})." if details else f"{base}."


__all__ = [
    "DEFAULT_MAX_SUBFOLDERS",
    "format_subfolder_scan_summary",
    "merge_discovered_paths",
    "scan_dataset_subfolders",
]
