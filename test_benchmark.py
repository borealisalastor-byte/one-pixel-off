import importlib.util
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

import torch
from torch import nn
from PIL import Image

import benchmark
import train_demo
from benchmark import bootstrap, score
from benchmark import cap_per_class, eurosat_parts, pct, bootstrap, run_dataset, score


class Brightness(nn.Module):
    def forward(self, x):
        value = (x.mean((1, 2, 3)) - 0.5) * 12
        return torch.stack((-value, value), dim=1)


def batches():
    for n in (0.3, 0.9):
        yield torch.full((1, 3, 8, 8), n), torch.tensor([0 if n < 0.5 else 1])


class ScoreTests(unittest.TestCase):
    def test_score_accepts_a_single_use_loader(self):
        rows, samples = score({"test": Brightness()}, batches())
        self.assertEqual(len(rows), 10)
        self.assertEqual(samples["test", "clean", 0]["hits"].numel(), 2)

class FitTests(unittest.TestCase):
    def test_zero_epochs_is_refused(self):
        x = torch.full((2, 3, 8, 8), 0.5)
        with self.assertRaises(ValueError):
            train_demo.fit("Standard", (x, torch.tensor([0, 1]), []),
                           (x, torch.tensor([0, 1]), []), ["a", "b"], 0)
class BootstrapTests(unittest.TestCase):
    def test_no_samples_reports_no_interval(self):
        empty = torch.zeros(0, dtype=torch.bool)
        lo, hi = bootstrap(empty, empty, 10, 1)
        self.assertTrue(np.isnan(lo).all())
        self.assertTrue(np.isnan(hi).all())

    def test_a_single_row_still_returns_an_interval(self):
        lo, hi = bootstrap(np.array([True, False]), np.array([True, True]), 20, 7)
        self.assertTrue(np.isfinite(lo).all())
class EurosatPartsTests(unittest.TestCase):
    def test_a_class_with_no_tiles_in_a_split_is_refused(self):
        # zip(*[]) is empty, so an empty bucket used to fail with
        # "not enough values to unpack" instead of naming the class.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eurosat.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for n in range(10):
                    buf = io.BytesIO()
                    Image.new("RGB", (8, 8)).save(buf, format="JPEG")
                    archive.writestr(f"2750/Class{n}/a.jpg", buf.getvalue())
            with self.assertRaises(ValueError):
                eurosat_parts(path, (1, 1, 1))


class CapPerClassTests(unittest.TestCase):
    def test_an_empty_bucket_stays_empty(self):
        # torch.tensor([]) is a float tensor and cannot index; a class with no
        # tiles used to raise IndexError instead of staying empty.
        parts = [(torch.zeros(0, 3, 8, 8), torch.zeros(0, dtype=torch.long), [])]
        trimmed = cap_per_class(parts, [1, 1, 1])
        self.assertEqual(trimmed[0][0].shape[0], 0)
        self.assertEqual(trimmed[0][2], [])


class RunDatasetTests(unittest.TestCase):
    def test_an_empty_seed_list_is_refused(self):
        with self.assertRaises(ValueError):
            run_dataset("fashion", Path("cache"), (1, 1, 1), [], 1, 10, 1)


class CliTests(unittest.TestCase):
    def test_a_non_positive_thread_count_is_refused(self):
        # benchmark.py used to reach torch.set_num_threads(0) and fail with a
        # RuntimeError instead of a usage error.
        with mock.patch("sys.argv", ["benchmark.py", "--threads", "0"]):
            with self.assertRaises(SystemExit) as caught:
                benchmark.main()
        self.assertEqual(caught.exception.code, 2)

    def test_a_non_integer_split_is_refused(self):
        # int('abc') used to raise a bare ValueError traceback.
        with mock.patch("sys.argv", ["benchmark.py", "--split", "abc"]):
            with self.assertRaises(SystemExit) as caught:
                benchmark.main()
        self.assertEqual(caught.exception.code, 2)

    def test_a_non_positive_bootstrap_is_refused(self):
        # bootstrap() returns NaN intervals for iterations < 1, so the run used
        # to succeed with a table of dashes.
        with mock.patch("sys.argv", ["benchmark.py", "--bootstrap", "0"]):
            with self.assertRaises(SystemExit) as caught:
                benchmark.main()
        self.assertEqual(caught.exception.code, 2)

    def test_an_unknown_dataset_is_refused(self):
        # An unknown name used to reach load_dataset() and raise a bare
        # ValueError naming a path the user never typed.
        with mock.patch("sys.argv", ["benchmark.py", "--datasets", "foo"]):
            with self.assertRaises(SystemExit) as caught:
                benchmark.main()
        self.assertEqual(caught.exception.code, 2)


# plot_benchmark.py is an optional script and matplotlib is only in the dev
# extra, so the CLI guard is checked when the plotting stack is installed.
@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is optional")
class PlotCliTests(unittest.TestCase):
    def test_a_missing_summary_is_refused(self):
        # open() used to escape as a FileNotFoundError traceback; the usual
        # cause is running the plot before benchmark.py.
        spec = importlib.util.spec_from_file_location(
            "plot_benchmark", Path(__file__).parent / "scripts" / "plot_benchmark.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "summary.csv"
            with mock.patch("sys.argv", ["plot_benchmark.py", "--summary", str(missing)]):
                with self.assertRaises(SystemExit) as caught:
                    module.main()
        self.assertEqual(caught.exception.code, 2)


class MarkdownTests(unittest.TestCase):
    def test_a_non_numeric_share_renders_as_a_dash(self):
        # np.isnan('x') raises a TypeError; a share that is not a number has
        # nothing to format and must read as missing, not crash the table.
        for value in ("x", [], {}, object()):
            self.assertEqual(pct(value), "—")

    def test_missing_share_renders_as_a_dash(self):
        self.assertEqual(pct(float("nan")), "—")
        self.assertEqual(pct(None), "—")
        self.assertEqual(pct(0.5), "50.0%")


if __name__ == "__main__":
    unittest.main()
