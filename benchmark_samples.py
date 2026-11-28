"""Prepare paired samples for offline, fixed-dataset classifier benchmarks."""
from pathlib import Path
import json

import torch
from torch.utils.data import DataLoader, TensorDataset

from Detection.Training.AutoAttackCLIP import (
    AutoAttackCLIP, AutoAttackConfig, CLIPClassifier,
)
from Utils import build_adv_loader, create_attack, denormalize_clip, normalize_clip

SUBMITTED_ATTACKS = ("pgd", "mifgsm", "flow", "cw", "autoattack")
COMPONENTS = {
    "autoattack_apgd_ce": "apgd-ce",
    "autoattack_apgd_dlr_targeted": "apgd-t",
    "autoattack_fab_targeted": "fab-t",
    "autoattack_square": "square",
}


class InputsMissing(Exception):
    """An experiment has no samples for its exact protocol."""


class MinimumNormBenchmark:
    def __init__(self, study, family):
        import foolbox as fb
        classifier = CLIPClassifier(study.model, study.tokenizer, study.classes,
                                    study.device, use_amp=False).to(study.device).eval()
        self.classifier = classifier
        self.bounds_model = fb.PyTorchModel(classifier, bounds=(0, 1), device=study.device)
        if family == "cw":
            self.cfg = ("cw_l2", 200, 0.005, 10, 5.0, 1)
            self.method = fb.attacks.L2CarliniWagnerAttack(
                binary_search_steps=1, steps=200, stepsize=0.005,
                confidence=10, initial_const=5.0, abort_early=False)
        else:
            self.cfg = ("fmn_l2", 100, 1.0, 0.05)
            self.method = fb.attacks.L2FMNAttack(steps=100, max_stepsize=1.0, gamma=0.05)

    def generate(self, images, labels):
        pixels = denormalize_clip(images).detach()
        with torch.amp.autocast(device_type=images.device.type, enabled=False):
            _, evaluated, _ = self.method(self.bounds_model, pixels, labels.long(), epsilons=None)
        return normalize_clip(evaluated).detach()


def classifier_benchmark(study, attack):
    if attack in ("cw", "fmn_l2"):
        return MinimumNormBenchmark(study, attack)
    if attack in COMPONENTS or attack == "autoattack_full":
        epsilon = 0.03 if study.dataset == "stl_10" else 0.04
        return AutoAttackCLIP(
            study.model, study.tokenizer, study.classes, study.device, study.dataset,
            AutoAttackConfig(eps=epsilon, seed=study.seed,
                             component=COMPONENTS.get(attack), tiny_fallback=False),
        )
    return create_attack(study.model, study.tokenizer, study.classes, study.device,
                         attack, study.dataset)


def perturbed_loader(study, split, attack):
    attacker = classifier_benchmark(study, attack)
    attacker.cache_identity = f"{study.name}:{study.pretrained}:{attack}"
    path = study.root / "images" / attack / f"{split}.pt"
    return build_adv_loader(study.clean[split], attacker, str(path), study.device, True)


def replay_path(base, family, dataset, model, seed, split="test", detector=None):
    path = Path(base) / family / dataset / model / f"seed_{seed}"
    if detector:
        path /= detector
    return path / f"{split}.pt"


def load_replay(path, indices, image_shape=None):
    if not path.is_file():
        raise InputsMissing(f"Missing {path}")
    metadata_path = path.with_suffix(".json")
    if not metadata_path.is_file():
        raise InputsMissing(f"Missing provenance file {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not all(isinstance(metadata.get(key), str) and metadata[key].strip()
               for key in ("source", "target", "protocol")):
        raise ValueError(f"{metadata_path} needs source, target, and protocol strings")
    artifact = torch.load(path, weights_only=True, map_location="cpu")
    images = artifact["images"]
    ids = artifact["indices"].tolist()
    if ids != list(indices):
        raise ValueError(f"Wrong or reordered sample IDs in {path}")
    if (images.ndim != 4 or images.shape[:2] != (len(ids), 3)
            or (image_shape is not None and tuple(images.shape[1:]) != tuple(image_shape))
            or not (images.is_floating_point() or images.dtype == torch.uint8)):
        raise ValueError(f"Invalid image tensor shape or type in {path}")
    if images.dtype == torch.uint8:
        images = images.float() / 255
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError(f"Images in {path} must be finite pixels in [0, 1]")
    return images.float(), metadata


def replay_loader(study, path, split="test"):
    clean = study.clean[split]
    indices = clean.dataset.indices
    pixels, provenance = load_replay(path, indices, clean.dataset[0][0].shape)
    labels = torch.tensor([clean.dataset[i][1] for i in range(len(indices))])
    data = TensorDataset(normalize_clip(pixels), labels)
    return DataLoader(data, batch_size=clean.batch_size, shuffle=False), provenance
