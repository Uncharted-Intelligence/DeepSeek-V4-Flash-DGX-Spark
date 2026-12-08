# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
"""Inputs pinned by digest: downloaded once, checked on every use."""

import hashlib
import os
import tempfile
import urllib.request


CHUNK_SIZE = 1 << 20


def sha256_file(path):
    """Hex SHA-256 of the file at path, streamed in fixed-size chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def pinned(path, url, sha256, transform=None):
    """The bytes at path, after downloading url there when missing (through transform, if given). Stops unless
    their sha256 is the pinned one, so every run and host uses the same input."""
    if not os.path.exists(path):
        with urllib.request.urlopen(url, timeout=300) as r:
            data = r.read()
        write_atomic(path, transform(data) if transform else data)
    with open(path, "rb") as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{path} is not the pinned input (sha256 {sha256}); delete it to download it again")
    return data


def pinned_path(path, url, sha256, timeout=300):
    """Ensure path exists (streaming from url when missing) and check its sha256 on every call without buffering it."""
    if not os.path.exists(path):
        download_atomic(path, url, sha256=sha256, timeout=timeout)
    if sha256_file(path) != sha256:
        raise SystemExit(f"{path} is not the pinned input (sha256 {sha256}); delete it to download it again")
    return path


def _atomic_write(path, write_fn):
    """Write through a temporary file of this writer's own, so concurrent first runs never see a partial file."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".download-")
    try:
        with os.fdopen(fd, "wb") as f:
            write_fn(f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def download_atomic(path, url, sha256=None, timeout=300):
    """Stream url through a temporary file, checking sha256 (if given) before replacing path."""
    def stream(f):
        h = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=timeout) as r:
            while chunk := r.read(CHUNK_SIZE):
                h.update(chunk)
                f.write(chunk)
        if sha256 is not None and h.hexdigest() != sha256:
            raise SystemExit(f"{url} is not the pinned input (sha256 {sha256})")
    _atomic_write(path, stream)


def write_atomic(path, data):
    """Write bytes through a temporary file of this writer's own."""
    _atomic_write(path, lambda f: f.write(data))
