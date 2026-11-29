import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import open_clip
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import Compose, Normalize

from Detection.Training.AutoAttackCLIP import AutoAttackCLIP, AutoAttackConfig
from Loader import sample_indices, sample_partitions
from review_core import Study
from review_plan import MODERN, QUICKGELU, SIGLIP, SEEDS, job_key, make_plan
from Utils import CLIP_MEAN, CLIP_STD


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(12, 16)
        self.logit_scale = nn.Parameter(torch.tensor(2.0))

    def encode_image(self, images):
        return self.embed(F.adaptive_avg_pool2d(images, (2, 2)).flatten(1))

    def encode_text(self, tokens):
        return tokens


def toy_tokens(prompts):
    return torch.stack([
        torch.randn(16, generator=torch.Generator().manual_seed(
            sum((i + 1) * ord(c) for i, c in enumerate(prompt))))
        for prompt in prompts
    ])


class ToyPerturbation:
    def generate(self, images, labels):
        return images + 0.3


class RevisionTests(unittest.TestCase):
    def test_split_sizes_and_identity(self):
        for size, counts in ((60000, (4200, 900, 900)), (13000, (910, 195, 195)),
                             (110000, (7700, 1650, 1650))):
            for seed in SEEDS:
                parts = sample_indices(size, seed)
                self.assertEqual(tuple(map(len, parts.values())), counts)
                self.assertEqual(len(set(sum(parts.values(), []))), sum(counts))
                self.assertEqual(parts, sample_indices(size, seed))
                self.assertNotEqual(parts, sample_indices(size, seed + 1))

    def test_shards_and_model_registrations(self):
        tsai = make_plan("tsai")
        cic = make_plan("cic")
        left, right = ({job_key(job) for job in jobs} for jobs in (tsai, cic))
        self.assertEqual((len(left), len(right)), (54, 54))
        self.assertFalse(left & right)
        self.assertEqual(left | right, {job_key(job) for job in make_plan()})
        for jobs in (tsai, cic):
            reviews = [job["reviewer"] for job in jobs]
            self.assertEqual(reviews, sorted(reviews))
        for model, pretrained in ((MODERN, "metaclip2_worldwide"), (QUICKGELU, "openai"),
                                  (SIGLIP, "webli")):
            self.assertTrue(open_clip.get_model_config(model), model)
            self.assertTrue(open_clip.get_pretrained_cfg(model, pretrained), (model, pretrained))

    def test_square_keeps_float_scores_with_autocast_encoder(self):
        benchmark = AutoAttackCLIP(
            ToyEncoder(), toy_tokens, [str(i) for i in range(10)],
            torch.device("cpu"), "cifar_10", AutoAttackConfig(component="square"),
        )
        images = torch.full((2, 3, 8, 8), 0.5)
        labels = torch.tensor([1, 2])
        with patch("Detection.Training.AutoAttackCLIP.amp_context",
                   side_effect=lambda *_args, **_kwargs: torch.autocast("cpu", dtype=torch.float16)):
            self.assertEqual(benchmark.classifier(images).dtype, torch.float16)
            margin, loss = benchmark.adversary.square.margin_and_loss(images, labels)
        self.assertEqual(margin.dtype, torch.float32)
        self.assertEqual(loss.dtype, torch.float32)

    def test_detector_cache_reuse(self):
        torch.set_num_threads(2)
        tensors = TensorDataset(torch.randn(800, 3, 8, 8).clamp(-0.7, 0.7), torch.arange(800) % 10)
        loaders = [DataLoader(ds, batch_size=8) for ds in sample_partitions(tensors, 44)]
        transforms = Compose([Normalize(CLIP_MEAN, CLIP_STD)])
        encoding = ToyEncoder(), None, transforms
        classes = [str(i) for i in range(10)]
        with (
            tempfile.TemporaryDirectory() as root,
            patch("review_core.create_model_and_transforms_cached", return_value=encoding),
            patch("review_core.open_clip.get_tokenizer", return_value=toy_tokens),
            patch("review_core.load_dataset_deterministic", return_value=(*loaders, classes)),
            patch("benchmark_samples.create_attack", return_value=ToyPerturbation()),
        ):
            job = make_plan()[0]
            study = Study(job, Path(root), torch.device("cpu"))
            self.assertEqual(study.feature_extractor().feature_dim, 43)
            state = study.fit()
            metrics = study.evaluate(state, study.collect("test"), study.collect("test", "pgd"))
            self.assertEqual(metrics["test_samples"], 12)
            self.assertIn("roc_auc", metrics)
            resumed = Study(job, Path(root), torch.device("cpu"))
            with patch.object(resumed, "collect", side_effect=AssertionError("refitting")):
                self.assertEqual(state["threshold"], resumed.fit()["threshold"])
            self.assertEqual(resumed.feature_extractor().arf_stats.mu.keys(),
                             study.feature_extractor().arf_stats.mu.keys())


if __name__ == "__main__":
    unittest.main()
