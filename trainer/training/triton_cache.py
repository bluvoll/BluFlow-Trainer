"""Treat malformed Triton group indexes as cache misses, not training failures."""

import json
import logging

from triton.runtime.cache import FileCacheManager


def _is_valid_group_data(data) -> bool:
    if not isinstance(data, dict):
        return False
    child_paths = data.get("child_paths", None)
    if not isinstance(child_paths, dict):
        return False
    return all(isinstance(k, str) and isinstance(v, str) for k, v in child_paths.items())


class RecoveringFileCacheManager(FileCacheManager):
    def get_group(self, filename):
        grp_filename = f"__grp__{filename}"
        if self.has_file(grp_filename):
            grp_filepath = self._make_path(grp_filename)
            try:
                with open(grp_filepath) as f:
                    grp_data = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError):
                logging.getLogger(__name__).warning(
                    "Ignoring malformed Triton cache index %s; rebuilding the kernel.",
                    grp_filepath,
                )
                return None
            if not _is_valid_group_data(grp_data):
                logging.getLogger(__name__).warning(
                    "Ignoring malformed Triton cache index %s; rebuilding the kernel.",
                    grp_filepath,
                )
                return None
        try:
            return super().get_group(filename)
        except (json.JSONDecodeError, UnicodeDecodeError, AttributeError, TypeError):
            # Do not unlink: another DDP rank may have repaired this index since
            # we read it. Triton recompiles on a miss and atomically replaces it.
            # Permission/disk errors still propagate instead of being hidden.
            logging.getLogger(__name__).warning(
                "Ignoring malformed Triton cache index %s; rebuilding the kernel.",
                self._make_path(grp_filename),
            )
            return None
