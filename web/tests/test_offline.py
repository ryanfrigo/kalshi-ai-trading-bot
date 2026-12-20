"""Run with python3 -I -B tests/test_offline.py after npm ci --ignore-scripts."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import runpy
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
make = runpy.run_path(str(ROOT / "scripts" / "pack-offline.py"))
EXERCISES = (
    "book-lab.html",
    "investigation.html",
    "order-effects.html",
    "paper-ledger.html",
    "playbook.html",
    "setup.html",
    "start.html",
)


class OfflineKit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = make["package"]()

    def test_clean_build_repeats_and_only_includes_named_material(self):
        self.assertEqual(self.bundle, make["package"]())
        with ZipFile(BytesIO(self.bundle)) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(
                sorted(archive.namelist()),
                sorted(
                    [f"KalshiBot/lessons/{name}" for name in EXERCISES]
                    + [
                        "KalshiBot/index.html",
                        "KalshiBot/README.txt",
                        "KalshiBot/LICENSES.txt",
                        "KalshiBot/SHA256SUMS",
                    ]
                ),
            )
            content = archive.read("KalshiBot/LICENSES.txt")
            for phrase in (
                b"React",
                b"Tailwind",
                b"MIT License",
                b"SIL OPEN FONT LICENSE",
            ):
                self.assertIn(phrase, content)
            entries = archive.read("KalshiBot/SHA256SUMS").decode().splitlines()
            self.assertEqual(len(entries), len(EXERCISES) + 3)
            self.assertIn(
                f"SHA256SUMS lists the other {len(entries)} files.",
                archive.read("KalshiBot/README.txt").decode(),
            )
            self.assertEqual(
                {line.split("  ")[1] for line in entries},
                {p.removeprefix("KalshiBot/") for p in archive.namelist()}
                - {"SHA256SUMS"},
            )
            for line in entries:
                checksum, name = line.split("  ")
                self.assertEqual(
                    sha256(archive.read("KalshiBot/" + name)).hexdigest(), checksum
                )
            self.assertIn(b"index.html", archive.read("KalshiBot/README.txt"))

    def test_standalone_files_keep_their_reviewed_bytes_and_local_navigation(self):
        with ZipFile(BytesIO(self.bundle)) as archive:
            for name in EXERCISES:
                before = (ROOT / "public" / name).read_bytes()
                if name == "playbook.html":
                    before = before.replace(b'href="/', b'href="../index.html#/')
                    self.assertIn(b'href="../index.html#/guide/sample"', before)
                self.assertEqual(archive.read("KalshiBot/lessons/" + name), before)

    def test_rejects_aliased_assets_and_a_path_outside_the_kit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "public").mkdir()
            sample = root / "example.txt"
            sample.write_bytes(b"excluded")
            (root / "public" / "setup.html").symlink_to(sample)
            for path in ("public/setup.html", "../example.txt", str(sample)):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    make["read_asset"](path, root)
            (root / "link").symlink_to(root / "public", target_is_directory=True)
            (root / "public" / "other.html").write_bytes(b"unlisted")
            with self.assertRaises(ValueError):
                make["read_asset"]("link/other.html", root)

    def test_truncated_script_and_external_sources_block_the_build(self):
        original = (ROOT / "public" / "setup.html").read_bytes()
        for change in (
            original.replace(b"<script>", b"<script>void 0;"),
            original.replace(b"connect-src 'none'", b"connect-src *"),
            original.replace(b"</body>", b'<img src="https://example.org/x"></body>'),
            original.replace(b"</body>", b'<iframe srcdoc="x"></iframe></body>'),
        ):
            self.assertNotEqual(change, original)
            with self.assertRaises(ValueError):
                make["validate_lesson"](change)

    def test_private_and_edited_ledgers_never_replace_the_fictional_example(self):
        from unittest.mock import patch

        read = make["read_asset"]
        name = "public/paper-ledger.html"
        sample = read(name)
        for invalid in (
            sample.replace(b"fictional-paper-v1", b"private-paper-v1"),
            sample.replace(b"DEMO-02", b"SENSITIVE"),
            sample + b"<!-- local notes -->",
        ):
            self.assertNotEqual(sample, invalid)
            with patch.dict(
                make["package"].__globals__,
                read_asset=lambda path: invalid if path == name else read(path),
            ):
                with self.assertRaisesRegex(ValueError, "fictional paper"):
                    make["package"]()

    def test_destination_is_exclusive_or_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = make["write_kit"](root, self.bundle)
            self.assertEqual(make["write_kit"](root, self.bundle), destination)
            self.assertEqual(destination.read_bytes(), self.bundle)
            destination.write_bytes(b"preserve unrelated content")
            with self.assertRaises(FileExistsError):
                make["write_kit"](root, self.bundle)
            self.assertEqual(destination.read_bytes(), b"preserve unrelated content")


if __name__ == "__main__":
    unittest.main()
