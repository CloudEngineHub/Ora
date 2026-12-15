"""Run in envs/lmms-eval with python -m unittest discover -s tests."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import datasets
from ora_lmms_eval.datasets import REVISIONS, configure_datasets


class FrozenDatasetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.original = self.enterContext(patch.object(datasets, "load_dataset"))
        split = datasets.Dataset.from_dict({"question": ["Which direction?"]})
        datasets.DatasetDict({"test": split}).save_to_disk(self.root / "erqa")
        self.manifest = {
            "task": "erqa",
            "repo": "FlagEval/ERQA",
            "name": None,
            "kwargs": {},
            "revision": REVISIONS["FlagEval/ERQA"],
            "samples": 1,
            "split": "test",
            "fingerprint": split._fingerprint,
        }

    def freeze(self, **changes):
        manifest = self.manifest | changes
        (self.root / "erqa.json").write_text(json.dumps(manifest))
        configure_datasets(self.root)

    def test_public_dataset_uses_pinned_revision_and_optional_credentials(self):
        configure_datasets(None)
        datasets.load_dataset("FlagEval/ERQA", token=True, split="test")
        self.original.assert_called_once_with(
            "FlagEval/ERQA", None, revision=REVISIONS["FlagEval/ERQA"], token=None, split="test"
        )

    def test_frozen_split_keeps_configuration_and_rejects_unknown_inputs(self):
        self.freeze()
        result = datasets.load_dataset("FlagEval/ERQA", cache_dir="/unused")
        self.assertEqual(result["test"][0]["question"], "Which direction?")
        with self.assertRaisesRegex(ValueError, "missing from"):
            datasets.load_dataset("echo840/OCRBench")
        with self.assertRaisesRegex(ValueError, "options"):
            datasets.load_dataset("FlagEval/ERQA", split="test")
        self.original.assert_not_called()

    def test_wrong_revision_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "identity"):
            self.freeze(revision="main")

    def test_truncated_or_replaced_dataset_is_rejected(self):
        for changes, error in [({"samples": 2}, "Incomplete"), ({"fingerprint": "wrong"}, "fingerprint")]:
            with self.subTest(**changes):
                self.freeze(**changes)
                with self.assertRaisesRegex(ValueError, error):
                    datasets.load_dataset("FlagEval/ERQA")
