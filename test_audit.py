import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from one_pixel_off import audit, audit_samples, perturb, save_report


class Brightness(nn.Module):
    def forward(self, x):
        score = (x.mean((1, 2, 3)) - 0.5) * 12
        return torch.stack((-score, score), dim=1)


class OneClass(nn.Module):
    def forward(self, x):
        return torch.zeros(len(x), 1)


class AuditTests(unittest.TestCase):
    def test_paired_counts_and_report(self):
        model = Brightness().train()
        x = torch.stack([torch.full((3, 8, 8), n) for n in [0.3, 0.9]])
        result = audit({"test": model}, [(x, torch.tensor([0, 1]))])
        rows, examples = result
        clean, strong = rows[0], rows[3]
        self.assertEqual((clean["n"], clean["correct"], clean["lost"]), (2, 2, 0))
        self.assertAlmostEqual(clean["ece"], 1-clean["confidence"])
        self.assertEqual((strong["correct"], strong["lost"], strong["loss_rate"]), (1, 1, 0.5))
        self.assertEqual(examples["test", "haze", 3][0]["predicted"], 1)
        self.assertTrue(model.training)
        with tempfile.TemporaryDirectory() as tmp:
            save_report(result, tmp, class_names=["dark", "light"])
            self.assertIn("data:image/png;base64,", (Path(tmp)/"report.html").read_text())
            self.assertEqual(len((Path(tmp)/"metrics.csv").read_text().splitlines()), 11)

    def test_borders_and_no_mutation(self):
        image = torch.ones(1, 3, 4, 7)
        self.assertTrue(torch.equal(perturb(image, "blur", 3), image))
        clipped = perturb(image, "occlusion", 3)
        self.assertEqual(int((clipped[0, 0] == .5).sum()), 4)
        self.assertTrue(image.eq(1).all())
        with self.assertRaises(ValueError):
            audit({"test": Brightness()}, [(image+1, torch.tensor([0]))])

    def test_audit_rejects_bad_example_counts_and_empty_batches(self):
        model = Brightness()
        x = torch.stack([torch.full((3, 8, 8), n) for n in [0.3, 0.9]])
        for bad in (1.5, True, -1):
            with self.assertRaises(ValueError):
                audit({"test": model}, [(x, torch.tensor([0, 1]))], examples_per_case=bad)
        with self.assertRaises(ValueError):
            audit({"test": model}, [(torch.empty(0, 3, 8, 8), torch.tensor([], dtype=torch.long))])

    def test_audit_samples_rejects_an_empty_loader(self):
        with self.assertRaises(ValueError):
            audit_samples({"test": Brightness()}, [])

    def test_audit_samples_rejects_an_empty_batch(self):
        # audit() refuses this up front; audit_samples() must fail the same way
        # instead of letting torch raise a RuntimeError from images.min().
        with self.assertRaises(ValueError):
            audit_samples({"test": Brightness()},
                          [(torch.empty(0, 3, 8, 8), torch.tensor([], dtype=torch.long))])

    def test_perturb_rejects_bad_shapes_and_types(self):
        image = torch.ones(1, 3, 4, 4)
        for bad in (torch.ones(3, 4, 4), torch.ones(1, 4, 4, 4), image.long()):
            with self.assertRaises(ValueError):
                perturb(bad, "haze", 1)
        for bad_level in (True, 1.0, 4, -1):
            with self.assertRaises(ValueError):
                perturb(image, "haze", bad_level)
        with self.assertRaises(ValueError):
            perturb(image, "fog", 1)
        self.assertTrue(torch.equal(perturb(image, "clean", 0), image))

    def test_audit_samples_validates_like_audit(self):
        model = Brightness()
        with self.assertRaises(ValueError):
            audit_samples({"test": model}, [(torch.full((1, 3, 8, 8), 2.0), torch.tensor([0]))])
        with self.assertRaises(ValueError):
            audit_samples({"test": model}, [(torch.full((1, 3, 8, 8), 0.5), torch.tensor([0.0]))])
        with self.assertRaises(ValueError):
            audit_samples({"test": OneClass()}, [(torch.full((1, 3, 8, 8), 0.5), torch.tensor([0]))])

    def test_ece_bins_is_configurable(self):
        model = Brightness()
        x = torch.stack([torch.full((3, 8, 8), n) for n in [0.3, 0.9]])
        loader = [(x, torch.tensor([0, 1]))]
        wide, _ = audit({"test": model}, loader)
        narrow, _ = audit({"test": model}, loader, ece_bins=5)
        self.assertAlmostEqual(wide[0]["ece"], 1-wide[0]["confidence"])
        self.assertGreaterEqual(narrow[0]["ece"], 0.0)
        for bad in (0, 1.5, True):
            with self.assertRaises(ValueError):
                audit({"test": model}, loader, ece_bins=bad)
    def test_save_report_guards_empty_rows_and_short_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_report(([], {}), tmp)
        model = Brightness()
        result = audit({"test": model}, [(torch.stack([torch.full((3, 8, 8), n) for n in [0.3, 0.9]]),
                                          torch.tensor([0, 1]))])
        with tempfile.TemporaryDirectory() as tmp:
            save_report(result, tmp, class_names=["dark"])
            report = (Path(tmp)/"report.html").read_text()
            self.assertIn("dark", report)
            self.assertIn("Confidence", report)

    def test_audit_leaves_a_recurrent_mode_untouched(self):
        model = nn.Sequential(nn.LSTM(3, 4, batch_first=True), nn.Linear(4, 2)).train()
        model[1].eval()
        x = torch.full((1, 3, 8, 8), 0.5)
        with self.assertRaises(ValueError):
            audit({"test": model}, [(x, torch.tensor([0]))])
        self.assertTrue(model.training)
        self.assertFalse(model[1].training)
    def test_metrics_rows_name_the_bin_count(self):
        result = audit({"test": Brightness()}, [(torch.ones(1, 3, 8, 8), torch.tensor([0]))], ece_bins=4)
        self.assertTrue(all(row["ece_bins"] == 4 for row in result[0]))
    def test_preprocess_runs_and_nested_modes_are_restored(self):
        seen = []

        def preprocess(x):
            seen.append(x.shape)
            return x

        model = nn.Sequential(nn.Sequential(nn.Dropout(0.1)), Brightness()).train()
        audit({"test": model}, [(torch.full((1, 3, 8, 8), 0.5), torch.tensor([0]))], preprocess=preprocess)
        self.assertEqual(len(seen), 10)
        self.assertTrue(model.training)
        self.assertTrue(model[0].training)
    def test_audit_rejects_a_non_callable_preprocess(self):
        with self.assertRaises(ValueError):
            audit({"test": Brightness()}, [(torch.ones(1, 3, 8, 8), torch.tensor([0]))], preprocess="normalise")

    def test_all_clean_wrong(self):
        result = audit({"test": Brightness()}, [(torch.ones(1, 3, 8, 8), torch.tensor([0]))])
        self.assertIsNone(result[0][0]["loss_rate"])


if __name__ == "__main__":
    unittest.main()
