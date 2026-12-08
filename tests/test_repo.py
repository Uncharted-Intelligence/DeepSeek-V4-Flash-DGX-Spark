import os
import re
import subprocess
import unittest
from pathlib import Path

from helpers import ROOT

SPDX = "SPDX-License-Identifier: Apache-2.0"
COPYRIGHT = "Copyright (c) 2026 Uncharted Intelligence"
CRATE_CODE_EXTS = {".rs", ".cu", ".cuh", ".c", ".h"}
THIRD_PARTY_LICENSES = ("deepseek-MIT.txt", "exllamav3-MIT.txt")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
HOME = re.compile(r"/home/\w|/Users/\w")
REL_NOTICE_PATH = re.compile(r"(?:\.\./)+(?:NOTICE|THIRD_PARTY\.md|third_party/[\w./-]+)")


ROOT_IGNORED_DIRS = {"models", "cache", "bench-runs", ".bench-venv"}
IGNORED_DIR_NAMES = {".git", "target", "_build", "__pycache__", ".pytest_cache"}
IGNORED_FILE_SUFFIXES = (".so", ".o", ".ptx", ".cubin", ".pyc", ".env")
IGNORED_FILE_NAMES = {".DS_Store", ".git"}


def walk_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        at_root = rel_dir == Path(".")
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in IGNORED_DIR_NAMES and not (at_root and d in ROOT_IGNORED_DIRS)
        )
        for name in sorted(filenames):
            if name in IGNORED_FILE_NAMES or name.endswith(IGNORED_FILE_SUFFIXES):
                continue
            path = Path(dirpath) / name
            if path.is_file():
                files.append(path)
    return files


def tracked():
    if (ROOT / ".git").exists():
        try:
            out = subprocess.run(
                ["git", "-c", "safe.directory=*", "ls-files", "-co", "--exclude-standard"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            return [ROOT / p for p in out.splitlines() if (ROOT / p).is_file()]
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
    return walk_repo_files(ROOT)


class RepoTest(unittest.TestCase):
    def test_docker_copy_sources_are_in_build_context(self):
        # .dockerignore starts with "*", so every COPY source needs its own "!" line.
        allowed = {line[1:].rstrip("/") for line in (ROOT / ".dockerignore").read_text().splitlines()
                   if line.startswith("!")}
        dockerfile_text = (ROOT / "Dockerfile").read_text()
        sources = []
        for line in dockerfile_text.splitlines():
            words = line.split()
            if words[:1] == ["COPY"] and not any(w.startswith("--from") for w in words):
                sources += [w.rstrip("/") for w in words[1:-1]]
        self.assertIn("NOTICE", sources)
        self.assertIn("THIRD_PARTY.md", sources)
        for src in sources:
            self.assertTrue((ROOT / src).exists(), f"COPY source {src} missing")
            parents = {"/".join(src.split("/")[:i]) for i in range(1, src.count("/") + 2)}
            self.assertTrue(parents & allowed, f"{src} is excluded by .dockerignore")
        self.assertIn("AS builder", dockerfile_text)
        self.assertIn("AS runtime", dockerfile_text)
        self.assertIn('ENTRYPOINT ["/usr/local/bin/dsv4-entrypoint"]', dockerfile_text)
        self.assertNotIn(SPDX, dockerfile_text)

    def test_license_headers(self):
        checked = 0
        for path in tracked():
            parts = path.relative_to(ROOT).parts
            is_code = (
                (parts[0] == "crates" and path.suffix in CRATE_CODE_EXTS)
                or (parts[0] == "scripts" and path.suffix == ".sh")
                or (parts[0] == "bench" and path.suffix == ".py")
            )
            if not is_code:
                continue
            checked += 1
            head = path.read_text().splitlines()[:5]
            self.assertTrue(any(SPDX in l for l in head), path)
            self.assertTrue(any(COPYRIGHT in l for l in head), path)
        self.assertGreater(checked, 0)

    def test_relative_notice_paths(self):
        root = ROOT.resolve()
        checked = 0
        for path in tracked():
            if path.relative_to(ROOT).parts[:1] != ("crates",):
                continue
            for rel_path in REL_NOTICE_PATH.findall(path.read_text()):
                checked += 1
                target = (path.parent / rel_path).resolve()
                self.assertTrue(
                    target.is_relative_to(root),
                    f"{path}: {rel_path} escapes repo root",
                )
                self.assertTrue(
                    target.is_file(),
                    f"{path}: {rel_path} resolves to missing {target}",
                )
        self.assertGreaterEqual(checked, 11)

    def test_licenses_present(self):
        license_text = (ROOT / "LICENSE").read_text()
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0", license_text)
        self.assertTrue((ROOT / "NOTICE").read_text().strip())
        self.assertTrue((ROOT / "THIRD_PARTY.md").read_text().strip())
        licenses_dir = ROOT / "third_party/LICENSES"
        self.assertTrue(licenses_dir.is_dir())
        for name in THIRD_PARTY_LICENSES:
            path = licenses_dir / name
            self.assertTrue(path.is_file(), path)
            self.assertTrue(path.read_text().strip(), path)

    def test_no_addresses_or_home_paths(self):
        for path in tracked():
            if path.name == "LICENSE" or "third_party" in path.parts:
                continue
            text = path.read_text()
            self.assertIsNone(IPV4.search(text.replace("127.0.0.1", "").replace("0.0.0.0", "")), path)
            self.assertIsNone(HOME.search(text), path)

    def test_scripts_executable(self):
        for path in sorted((ROOT / "scripts").glob("*.sh")):
            if path.name == "lib.sh":
                continue
            self.assertTrue(path.stat().st_mode & 0o111, f"{path} is not executable")

    def test_tracked_fallback_without_git(self):
        import shutil
        import tempfile
        import test_repo

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        for rel in (
            "README.md",
            "configs/tp1.env.example",
            "secret.env",
            "target/debug/out.rs",
            "models/weights.bin",
            "crates/foo/lib.so",
            "crates/foo/bar.o",
            "crates/foo/src/lib.rs",
            "scripts/run.sh",
            ".DS_Store",
            "__pycache__/x.pyc",
        ):
            p = tmp / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("ok")

        walked = {p.relative_to(tmp).as_posix() for p in walk_repo_files(tmp)}
        self.assertEqual(
            walked,
            {"README.md", "configs/tp1.env.example", "crates/foo/src/lib.rs", "scripts/run.sh"},
        )

        orig_root = test_repo.ROOT
        test_repo.ROOT = tmp
        try:
            via_tracked = {p.relative_to(tmp).as_posix() for p in test_repo.tracked()}
        finally:
            test_repo.ROOT = orig_root
        self.assertEqual(via_tracked, walked)


if __name__ == "__main__":
    unittest.main()
