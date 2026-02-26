"""Vault filesystem scanner for vault-kb."""

from __future__ import annotations

import os
from typing import List, Tuple

from src.sync.state_store import StateStore
from src.utils.hashing import file_hash
from src.utils.logging import get_logger

logger = get_logger(__name__)


def scan_vault(vault_path: str, exclude_folders: List[str]) -> List[str]:
    """Walk *vault_path* and return the paths of all non-excluded ``.md`` files.

    Parameters
    ----------
    vault_path:
        Root directory of the Obsidian vault.
    exclude_folders:
        Directory names (not full paths) to skip.  Comparison is
        case-sensitive and checks each path component individually.

    Returns
    -------
    Sorted list of absolute ``.md`` file paths.
    """
    exclude_set = set(exclude_folders)
    results: list[str] = []

    if not os.path.isdir(vault_path):
        logger.warning("Vault path does not exist", extra={"vault_path": vault_path})
        return results

    for dirpath, dirnames, filenames in os.walk(vault_path, topdown=True):
        # Prune excluded directories in-place so os.walk doesn't descend.
        dirnames[:] = [
            d for d in dirnames if d not in exclude_set and not d.startswith(".")
        ]
        for filename in filenames:
            if filename.endswith(".md"):
                full_path = os.path.join(dirpath, filename)
                results.append(full_path)

    results.sort()
    logger.debug(
        "Vault scan complete",
        extra={"vault_path": vault_path, "file_count": len(results)},
    )
    return results


def find_changes(
    scanner_files: List[str],
    state_store: StateStore,
) -> Tuple[List[str], List[str], List[str]]:
    """Compare the current vault listing against recorded sync state.

    Parameters
    ----------
    scanner_files:
        The list of ``.md`` paths returned by :func:`scan_vault`.
    state_store:
        Open SQLite state store containing previously indexed file records.

    Returns
    -------
    A three-tuple ``(new_files, modified_files, deleted_files)`` where each
    element is a list of absolute file paths.

    Detection logic
    ---------------
    * **New**: path is in *scanner_files* but not in the store (or previously
      marked deleted).
    * **Modified**: path is in both sets, but either mtime or content hash has
      changed since the last successful index.
    * **Deleted**: path is in the store with status ``'indexed'`` but is no
      longer present in *scanner_files*.
    """
    scanner_set = set(scanner_files)

    indexed_records: dict[str, dict] = {
        rec["file_path"]: rec for rec in state_store.get_all_indexed()
    }
    indexed_set = set(indexed_records.keys())

    new_files: list[str] = []
    modified_files: list[str] = []
    deleted_files: list[str] = list(indexed_set - scanner_set)

    for path in scanner_files:
        if path not in indexed_set:
            new_files.append(path)
        else:
            record = indexed_records[path]
            try:
                stat = os.stat(path)
            except FileNotFoundError:
                # Disappeared between scan and stat — treat as deleted.
                deleted_files.append(path)
                continue

            mtime_changed = abs(stat.st_mtime - record["mtime"]) > 0.001
            if mtime_changed:
                # Only re-hash when mtime has changed (performance optimisation).
                try:
                    current_hash = file_hash(path)
                except Exception as exc:
                    logger.warning(
                        "Cannot hash file — treating as modified",
                        extra={"path": path, "error": str(exc)},
                    )
                    modified_files.append(path)
                    continue

                if current_hash != record["content_hash"]:
                    modified_files.append(path)

    logger.info(
        "Change detection complete",
        extra={
            "new": len(new_files),
            "modified": len(modified_files),
            "deleted": len(deleted_files),
        },
    )
    return new_files, modified_files, deleted_files
