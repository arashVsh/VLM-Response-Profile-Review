"""Shared frozen backbone, split, feature, and detector state for review studies."""
from pathlib import Path
from time import perf_counter

import numpy as np
import open_clip
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import Normalize
from tqdm import tqdm

from Constants import Datasets, Models
from Detection.Pretraining.ARFStats import ARFStats
from Detection.Pretraining.Anchors import AnchorBank
from Detection.Pretraining.PromptGraph import PromptGraph
from Detection.Training.FeatureExtractor import FeatureExtractor
from Detection.Training.MSA import MSAComputer
from Detection.Training.TrainDetectorEnergy import (
    EnergyDetector, EnergyTrainConfig, EnergyTrainDetector,
)
from Utils import (
    CLIP_MEAN, CLIP_STD, amp_context, build_text_features, create_model_and_transforms_cached,
    denormalize_clip, load_dataset_deterministic, normalize_clip, set_global_seed,
)
from benchmark_samples import perturbed_loader
from geometry_baselines import detection_metrics, select_threshold
from review_plan import MODERN, MODERN_REVISION, QUICKGELU, SIGLIP


FEATURE_GROUPS = {
    "category": tuple(range(30)),
    "graph": tuple(range(30, 38)),
    "residual": (38, 39),
    "stability": (40, 41),
}
ALL_FEATURES = tuple(range(43))


class CanonicalEncoder(nn.Module):
    """Keep pixel transforms in the existing CLIP coordinate system."""
    def __init__(self, encoder, normalization):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("mean", torch.tensor(normalization.mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(normalization.std).view(1, 3, 1, 1))

    @property
    def logit_scale(self):
        return self.encoder.logit_scale

    def encode_image(self, images):
        canonical_mean = images.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
        canonical_std = images.new_tensor(CLIP_STD).view(1, 3, 1, 1)
        pixels = images * canonical_std + canonical_mean
        return self.encoder.encode_image((pixels - self.mean) / self.std)

    def encode_text(self, tokens):
        return self.encoder.encode_text(tokens)


def atomic_tensor(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


class Study:
    def __init__(self, job, output, device):
        self.dataset, self.name, self.seed = (job[k] for k in ("dataset", "model", "seed"))
        self.root = output / self.dataset / self.name / f"seed_{self.seed}"
        self.model_revision = MODERN_REVISION if self.name == MODERN else None
        if self.model_revision:
            self.root /= self.model_revision
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = device
        set_global_seed(self.seed)
        if self.name == MODERN:
            self.pretrained = "metaclip2_worldwide"
        elif self.name == SIGLIP:
            self.pretrained = "webli"
            tokenizer_name = self.name
        elif self.name == QUICKGELU:
            self.pretrained = "openai"
            tokenizer_name = self.name
        else:
            self.pretrained = Models.get_config(self.name)["pretrained"]
            tokenizer_name = self.name
        self.model, _, self.preprocess = create_model_and_transforms_cached(
            self.name, pretrained=self.pretrained, force_quick_gelu=self.name == MODERN)
        if self.name == MODERN:
            from open_clip.tokenizer import HFTokenizer
            self.tokenizer = HFTokenizer("facebook/xlm-v-base", context_length=77)
        else:
            self.tokenizer = open_clip.get_tokenizer(tokenizer_name)
        normalization = self.preprocess.transforms[-1]
        if not isinstance(normalization, Normalize):
            raise ValueError("Unexpected backbone pixel normalization")
        if (tuple(normalization.mean), tuple(normalization.std)) != (CLIP_MEAN, CLIP_STD):
            self.model = CanonicalEncoder(self.model, normalization)
            self.preprocess.transforms[-1] = Normalize(CLIP_MEAN, CLIP_STD)
        self.model = self.model.to(device).eval().requires_grad_(False)
        batch_size = Datasets.get_config(self.dataset)["batch_size"]
        if self.name == MODERN:
            batch_size = 8
        train, val, test, self.classes = load_dataset_deterministic(
            self.dataset, self.preprocess, batch_size)
        self.clean = {"train": train, "val": val, "test": test}
        self.text = build_text_features(self.model, self.tokenizer, self.classes, device)
        self.extractors = {}
        self.adversarial = {}

    @property
    def manifest(self):
        return {
            "data_fraction": 0.10,
            "pretrained": self.pretrained,
            "model_revision": self.model_revision,
            "split_indices": {key: list(loader.dataset.indices)
                              for key, loader in self.clean.items()},
        }

    def attack(self, split, attack):
        key = (split, attack)
        if key not in self.adversarial:
            self.adversarial[key] = perturbed_loader(self, split, attack)
        return self.adversarial[key]

    def feature_extractor(self, prompt_variant="original", one_view=False):
        key = (prompt_variant, one_view)
        if key in self.extractors:
            return self.extractors[key]
        if one_view:
            full = self.feature_extractor(prompt_variant)
            extractor = FeatureExtractor(self.model, full.anchors, full.graph, self.device,
                                         arf_stats=full.arf_stats)
        else:
            anchors = AnchorBank(self.model, self.tokenizer, self.device)
            if prompt_variant != "original":
                generator = torch.Generator().manual_seed(self.seed)
                categories = dict(anchors.categories)
                if prompt_variant == "five_per_category":
                    categories = {
                        name: [prompts[i] for i in torch.randperm(
                            len(prompts), generator=generator)[:5].tolist()]
                        for name, prompts in categories.items()
                    }
                elif prompt_variant == "alternative_style":
                    categories = {name: [f"an image showing {p.removeprefix('a photo of ')}"
                                         for p in prompts] for name, prompts in categories.items()}
                elif prompt_variant == "omit_animals":
                    del categories["animal"]
                else:
                    raise ValueError(f"Unknown prompt variant: {prompt_variant}")
                anchors = AnchorBank(self.model, self.tokenizer, self.device, categories)
            graph = PromptGraph(anchors, self.device, k=8)
            msa = MSAComputer(self.device, anchor_bank=anchors)
            arf = ARFStats(model=self.model, anchor_bank=anchors, device=self.device)
            statistics = self.root / "references" / f"{prompt_variant}.pt"
            if statistics.exists():
                state = torch.load(statistics, map_location="cpu", weights_only=True)
                arf.load_state_dict(state)
            else:
                arf.fit(self.clean["train"])
                atomic_tensor(statistics, arf.state_dict())
            extractor = FeatureExtractor(
                self.model, anchors, graph, self.device, arf_stats=arf, msa_computer=msa)
        self.extractors[key] = extractor
        return extractor

    @torch.no_grad()
    def collect(self, split, attack="clean", prompt_variant="original", raw=False,
                loader=None, cache=True):
        path = self.root / "features" / ("embeddings" if raw else prompt_variant) / attack / f"{split}.pt"
        if cache and path.exists():
            return torch.load(path, map_location="cpu", weights_only=True)
        if raw and cache:
            shared = self.root / "features" / "original" / attack / f"{split}.pt"
            if shared.exists():
                cached = torch.load(shared, map_location="cpu", weights_only=True)
                return {"features": cached["embeddings"], "embeddings": cached["embeddings"],
                        "labels": cached["labels"]}
        if loader is None:
            loader = self.clean[split] if attack == "clean" else self.attack(split, attack)
        features, embeddings, labels = [], [], []
        fe = None if raw else self.feature_extractor(prompt_variant)
        for images, y in tqdm(loader, desc=f"{split}/{attack} features", leave=False):
            images = images.to(self.device)
            with amp_context(self.device):
                if raw:
                    encoded = self.model.encode_image(images).float()
                    phi = F.normalize(encoded, dim=-1)
                    z = phi
                else:
                    phi, debug = fe.phi(images, return_debug=True)
                    z = debug["zI"]
            features.append(phi.float().cpu())
            embeddings.append(z.float().cpu())
            labels.append(y.cpu())
        result = {"features": torch.cat(features), "embeddings": torch.cat(embeddings),
                  "labels": torch.cat(labels)}
        if cache:
            atomic_tensor(path, result)
        return result

    def fit(self, attack="pgd", variant="full", indices=None, prompt_variant="original",
            weights=None, raw=False):
        path = self.root / "detectors" / prompt_variant / attack / f"{variant}.pt"
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=True)
        fit_loaders = []
        for split, family in (("train", "clean"), ("val", "clean"),
                              ("train", attack), ("val", attack)):
            data = self.collect(split, family, prompt_variant, raw=raw)
            x = data["features"] if indices is None else data["features"][:, indices]
            fit_loaders.append(DataLoader(TensorDataset(x, data["labels"]),
                                          batch_size=self.clean[split].batch_size))
        set_global_seed(self.seed)
        trainer = EnergyTrainDetector(
            type("FeatureDimensions", (), {"feature_dim": x.shape[1]})(), self.model,
            self.tokenizer, self.classes, self.device, EnergyTrainConfig(device=self.device))
        threshold = trainer.fit(*fit_loaders, str(path.parent / (variant + "_curves")),
                                precomputed=True, feature_weights=weights)
        state = {
            "state": {k: v.cpu() for k, v in trainer.detector.state_dict().items()},
            "dim": x.shape[1], "mean": trainer.clean_mean.cpu(),
            "invstd": trainer.clean_cov_inv_sqrt.cpu(), "threshold": float(threshold),
            "indices": None if indices is None else list(indices),
        }
        atomic_tensor(path, state)
        return state

    def detector(self, state):
        detector = EnergyDetector(state["dim"]).to(self.device).eval()
        detector.load_state_dict(state["state"])
        return detector, state["mean"].to(self.device), state["invstd"].to(self.device)

    @torch.no_grad()
    def scores(self, state, data):
        detector, center, scale = self.detector(state)
        x = data["features"]
        if state["indices"] is not None:
            x = x[:, state["indices"]]
        return torch.cat([detector((chunk.to(self.device) - center) * scale).float().cpu()
                          for chunk in x.split(256)])

    def paired_metrics(self, clean, perturbed):
        labels = clean["labels"]
        if not torch.equal(labels, perturbed["labels"]):
            raise ValueError("Clean and adversarial labels are not aligned")
        clean_prediction, perturbed_prediction = (
            (entry["embeddings"] @ self.text.float().cpu().T).argmax(1)
            for entry in (clean, perturbed)
        )
        initially_correct = clean_prediction.eq(labels)
        successful = initially_correct & perturbed_prediction.ne(labels)
        return {
            "clean_classification_accuracy": float(initially_correct.float().mean()),
            "adversarial_classification_accuracy": float(perturbed_prediction.eq(labels).float().mean()),
            "attack_success_rate": int(successful.sum()) / int(initially_correct.sum())
            if initially_correct.any() else None,
            "successful_examples": int(successful.sum()),
            "initially_correct": int(initially_correct.sum()),
            "test_samples": len(labels),
        }, successful

    def evaluate(self, state, clean, perturbed, paired=None):
        classifier, successful = paired if paired is not None else self.paired_metrics(clean, perturbed)
        scores = self.scores(state, clean), self.scores(state, perturbed)
        return scored_metrics(*scores, state["threshold"], successful) | classifier


def scored_metrics(clean, adversarial, threshold, successful):
    result = detection_metrics(clean, adversarial, threshold)
    result["threshold"] = float(threshold)
    result["successful_only"] = (
        detection_metrics(clean[successful], adversarial[successful], threshold)
        if successful.any() else None
    )
    return result


def calibrate(clean, adversarial, orient=False):
    sign = -1 if orient and detection_metrics(clean, adversarial, 0)["roc_auc"] < 0.5 else 1
    return select_threshold(sign * clean, sign * adversarial), sign


@torch.no_grad()
def measure(device, loader, predictors):
    result = {}
    for name, predict in predictors.items():
        synchronize = torch.cuda.synchronize if device.type == "cuda" else lambda _: None
        data = iter(loader)
        example = next(data)[0][:1].to(device)
        for _ in range(8):
            predict(example)
        elapsed = []
        for images, _ in loader:
            for image in images.split(1):
                image = image.to(device)
                synchronize(device)
                start = perf_counter()
                predict(image)
                synchronize(device)
                elapsed.append(1000 * (perf_counter() - start))
        result[name] = {"ms_per_image": float(np.mean(elapsed)), "p95_ms": float(np.percentile(elapsed, 95)),
                        "images_per_second": 1000 / float(np.mean(elapsed)), "samples": len(elapsed)}
    return result
