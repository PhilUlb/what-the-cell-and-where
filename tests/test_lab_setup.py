"""Synthetic input-contract checks; these are not Kaggle execution evidence."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts.helpers.input_helper import MissingInputsError, verify_original_inputs
from scripts.helpers.path_helper import SETUP_DIR


class OriginalInputChecks(unittest.TestCase):
    def setUp(self):
        fixtures = SETUP_DIR / "validation"
        fixtures.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=fixtures)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.prepared = self.root / "prepared"
        self.output = self.root / "evidence"

    def make_inputs(self, directory):
        (directory / "train").mkdir(parents=True)
        with (directory / "train.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "annotation", "width", "height", "cell_type"])
            writer.writerow(["example", "1 1", 3, 2, "synthetic"])
            writer.writerow(["example", "3 1", 3, 2, "synthetic"])
        Image.new("L", (3, 2), 80).save(directory / "train/example.png")

    def check_inputs(self, **kwargs):
        return verify_original_inputs(self.raw, self.prepared, self.output, **kwargs)

    def make_bundle(self):
        source = self.root / "source"
        self.make_inputs(source)
        bundle = self.raw / "sartorius-cell-instance-segmentation.zip"
        with ZipFile(bundle, "w") as archive:
            archive.write(source / "train.csv", "train.csv")
            archive.write(source / "train/example.png", "train/example.png")
            archive.writestr("train_semi_supervised/unused.png", b"not an input")
            archive.writestr("../escaped.csv", b"must not be extracted")
        return bundle

    def test_missing_data_is_pending_and_strict_execution_fails(self):
        self.assertEqual(self.check_inputs(allow_missing=True)["status"], "pending")
        self.assertFalse((self.output / "input_manifest.json").exists())
        with self.assertRaises(MissingInputsError):
            self.check_inputs()

    def test_repeated_annotation_ids_and_stable_manifest(self):
        self.make_inputs(self.raw)
        first = self.check_inputs()
        manifest = (self.output / "input_manifest.json").read_bytes()
        second = self.check_inputs()
        self.assertEqual(first["image_count"], 1)
        self.assertEqual(first["annotation_rows"], 2)
        self.assertEqual(first["input_id"], second["input_id"])
        self.assertEqual(second["manifest_action"], "verified")
        self.assertEqual(manifest, (self.output / "input_manifest.json").read_bytes())

    def test_changed_original_does_not_replace_manifest(self):
        self.make_inputs(self.raw)
        self.check_inputs()
        manifest = (self.output / "input_manifest.json").read_bytes()
        Image.new("L", (3, 2), 90).save(self.raw / "train/example.png")
        with self.assertRaisesRegex(ValueError, "Inputs changed"):
            self.check_inputs()
        self.assertEqual(manifest, (self.output / "input_manifest.json").read_bytes())

    def test_zip_is_preserved_and_only_training_inputs_are_materialized(self):
        bundle = self.make_bundle()
        digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
        result = self.check_inputs()
        self.assertEqual(result["status"], "ready")
        self.assertEqual(digest, hashlib.sha256(bundle.read_bytes()).hexdigest())
        files = sorted(
            p.relative_to(self.prepared).as_posix()
            for p in self.prepared.rglob("*")
            if p.is_file()
        )
        self.assertEqual(files, ["train.csv", "train/example.png"])
        self.assertFalse((self.root / "escaped.csv").exists())

    def test_separate_csv_and_flat_train_zip(self):
        source = self.root / "source"
        self.make_inputs(source)
        (self.raw / "train.csv").write_bytes((source / "train.csv").read_bytes())
        with ZipFile(self.raw / "train.zip", "w") as archive:
            archive.write(source / "train/example.png", "example.png")
        self.assertEqual(self.check_inputs()["status"], "ready")

    def test_different_prepared_bytes_are_not_overwritten(self):
        self.make_bundle()
        self.check_inputs()
        image = self.prepared / "train/example.png"
        Image.new("L", (3, 2), 100).save(image)
        changed = image.read_bytes()
        with self.assertRaisesRegex(ValueError, "Existing prepared input differs"):
            self.check_inputs()
        self.assertEqual(changed, image.read_bytes())

    def test_bad_dimensions_are_not_accepted_in_pending_mode(self):
        self.make_inputs(self.raw)
        Image.new("L", (4, 2), 80).save(self.raw / "train/example.png")
        with self.assertRaisesRegex(ValueError, "dimensions disagree"):
            self.check_inputs(allow_missing=True)
        self.assertEqual(
            json.loads((self.output / "input_status.json").read_text())["status"],
            "invalid",
        )
        self.assertFalse((self.output / "input_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
