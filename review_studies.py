"""Defensive measurements organized by the review questions."""
from itertools import combinations
from math import factorial
from pathlib import Path
import json

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from benchmark_samples import (
    COMPONENTS, SUBMITTED_ATTACKS, InputsMissing, replay_loader, replay_path,
)
from geometry_baselines import (
    GeometryBaselineConfig, calculate_candidate_scores, choose_baselines,
    detection_metrics, fit_geometry_state,
)
from review_core import (
    ALL_FEATURES, FEATURE_GROUPS, Study, calibrate, measure, scored_metrics,
)
from review_plan import MODERN
from Utils import amp_context, denormalize_clip, get_device, load_dataset_deterministic, normalize_clip


def feature_ablation(study):
    group_names = tuple(FEATURE_GROUPS)
    test_clean = study.collect("test")
    test_adv = study.collect("test", "pgd")
    paired = study.paired_metrics(test_clean, test_adv)
    subsets = {}
    auc = {}
    for size in range(len(group_names) + 1):
        for groups in combinations(group_names, size):
            key = "+".join(groups) or "norm_only"
            indices = (*[index for group in groups for index in FEATURE_GROUPS[group]], 42)
            full = indices == ALL_FEATURES
            state = study.fit(variant="full" if full else key, indices=None if full else indices)
            rows = study.evaluate(state, test_clean, test_adv, paired)
            subsets[key] = {"dimension": len(indices), **rows}
            auc[frozenset(groups)] = rows["roc_auc"]

    raw = study.fit(variant="raw_embedding_mlp", raw=True)
    raw_metrics = study.evaluate(raw, study.collect("test", raw=True),
                                 study.collect("test", "pgd", raw=True))
    shapley = {}
    interactions = {}
    for name in group_names:
        shapley[name] = sum(
            factorial(len(groups)) * factorial(3 - len(groups)) / factorial(4)
            * (auc[groups | {name}] - score)
            for groups, score in auc.items() if name not in groups
        )
    for left, right in combinations(group_names, 2):
        deltas = [auc[groups | {left, right}] - auc[groups | {left}]
                  - auc[groups | {right}] + score
                  for groups, score in auc.items() if not groups.intersection((left, right))]
        interactions[f"{left}+{right}"] = sum(deltas) / len(deltas)

    validation_clean = study.collect("val")
    validation_adv = study.collect("val", "pgd")
    candidates = [("unit", study.fit(), 1.0, None)]
    for group, indices in FEATURE_GROUPS.items():
        for weight in (0.5, 2.0):
            scales = torch.ones(43)
            scales[list(indices)] = weight
            name = f"weight_{group}_{weight:g}"
            candidates.append((name, study.fit(variant=name, weights=scales), weight, group))
    validation = {
        name: detection_metrics(study.scores(state, validation_clean),
                                study.scores(state, validation_adv),
                                state["threshold"])["roc_auc"]
        for name, state, _, _ in candidates
    }
    selected, state, weight, group = max(candidates, key=lambda row: validation[row[0]])
    weighted = study.evaluate(state, test_clean, test_adv, paired)
    return {"subsets": subsets, "no_prompt_features": raw_metrics,
            "group_shapley_auc": shapley, "mean_pairwise_auc_interaction": interactions,
            "fusion": {"validation_auc": validation, "selected": selected,
                       "group": group, "weight": weight, "test": weighted}}


def prompt_sensitivity(study):
    results = {}
    for variant in ("original", "five_per_category", "alternative_style", "omit_animals"):
        fe = study.feature_extractor(variant)
        state = study.fit(prompt_variant=variant)
        test = study.collect("test", prompt_variant=variant)
        results[variant] = {
            "prompts": fe.anchors.categories,
            "dimension": fe.feature_dim,
            "pgd": study.evaluate(state, test, study.collect("test", "pgd", variant)),
            "mifgsm": study.evaluate(state, test, study.collect("test", "mifgsm", variant)),
        }
    if study.seed == 44:
        import matplotlib.pyplot as plt
        original = study.feature_extractor()
        image = study.clean["test"].dataset[0][0].unsqueeze(0)
        with torch.no_grad(), amp_context(study.device):
            _, evidence = original.phi(image, return_debug=True)
        profile = (evidence["zI"].float() @ original.zT.T)[0].cpu()
        fig, (picture, chart) = plt.subplots(1, 2, figsize=(10, 3.4),
                                            gridspec_kw={"width_ratios": [1, 3]})
        picture.imshow(denormalize_clip(image)[0].permute(1, 2, 0))
        picture.set_title("CIFAR-10 test image")
        picture.axis("off")
        centers = []
        for name, ids in original.anchors.category_to_indices.items():
            chart.bar(ids, profile[ids].tolist(), width=0.8)
            centers.append(sum(ids) / len(ids))
        chart.set_xticks(centers, labels=list(original.anchors.category_to_indices), rotation=25)
        chart.set_ylabel("Image–text cosine similarity")
        chart.axhline(0, color="black", linewidth=0.7)
        fig.tight_layout()
        fig.savefig(study.root / "semantic_categories.pdf")
        plt.close(fig)
    return results


def confidence(study, data):
    scale = float(study.model.logit_scale.detach().exp())
    return (scale * (data["embeddings"] @ study.text.cpu().float().T)).softmax(1).amax(1)


@torch.no_grad()
def squeeze_scores(study, loader):
    scores = []
    scale = study.model.logit_scale.detach().exp()
    text = study.text
    for images, _ in loader:
        pixels = denormalize_clip(images.to(study.device))
        quantized = (pixels * 31).round() / 31
        padded = F.pad(pixels, (0, 1, 0, 1), mode="replicate")
        patches = padded.unfold(2, 2, 1).unfold(3, 2, 1).flatten(-2)
        smoothed = patches.sort(dim=-1).values[..., 2]
        def probs(data):
            with amp_context(study.device):
                z = F.normalize(study.model.encode_image(normalize_clip(data)).float(), dim=1)
                logits = (z @ text.T).float()
            return (logits * scale).softmax(1)
        base = probs(pixels)
        scores.append(torch.stack([(base - probs(view)).abs().sum(1)
                                   for view in (quantized, smoothed)]).amax(0).cpu())
    return torch.cat(scores)


class GeometryComparison:
    def __init__(self, study, training_attack):
        self.study = study
        self.cfg = GeometryBaselineConfig()
        references = study.collect("train", raw=True)["embeddings"][:self.cfg.reference_samples]
        self.state = fit_geometry_state(references, self.cfg, study.device)
        self.settings = choose_baselines(
            self.candidates(study.collect("val", raw=True)),
            self.candidates(study.collect("val", training_attack, raw=True)),
            self.cfg,
        )

    def candidates(self, data, selection=None):
        return calculate_candidate_scores(data["embeddings"], self.state, self.cfg,
                                          self.study.device, selection)

    def compare(self, clean, attacked, successful, name=None):
        clean_scores = self.candidates(clean, self.settings)
        attack_scores = self.candidates(attacked, self.settings)
        return {
            method: scored_metrics(clean_scores[setting["score_key"]],
                                   attack_scores[setting["score_key"]],
                                   setting["threshold"], successful)
            for method, setting in self.settings.items() if name is None or method == name
        }


def defense_comparison(study):
    state = study.fit()
    geometry = GeometryComparison(study, "pgd")
    clean = study.collect("test")
    val_clean, val_pgd = study.collect("val"), study.collect("val", "pgd")
    msp_threshold, sign = calibrate(confidence(study, val_clean), confidence(study, val_pgd),
                                    orient=True)
    fs_threshold, _ = calibrate(squeeze_scores(study, study.clean["val"]),
                                squeeze_scores(study, study.attack("val", "pgd")))
    clean_squeezed = squeeze_scores(study, study.clean["test"])
    rows = {}
    for attack in ("pgd", "mifgsm", "flow", "autoattack"):
        attacked = study.collect("test", attack)
        paired = study.paired_metrics(clean, attacked)
        _, success = paired
        rows[attack] = {
            "response_profile": study.evaluate(state, clean, attacked, paired),
            "msp": scored_metrics(sign * confidence(study, clean),
                                  sign * confidence(study, attacked), msp_threshold, success),
            "feature_squeezing": scored_metrics(clean_squeezed,
                                               squeeze_scores(study, study.attack("test", attack)),
                                               fs_threshold, success),
            **geometry.compare(clean, attacked, success),
        }
    return {"attack_results": rows, "msp_score_direction": sign,
            "geometry_selection": geometry.settings}


def distribution_shift(study):
    state = study.fit()
    transform_names = ("brightness", "resize", "gaussian_noise")
    test = study.clean["test"]

    def corrupt(kind):
        generator = torch.Generator().manual_seed(study.seed)
        for images, labels in test:
            pixels = denormalize_clip(images)
            if kind == "brightness":
                pixels = (pixels * 0.65).clamp(0, 1)
            elif kind == "resize":
                h, w = pixels.shape[-2:]
                pixels = F.interpolate(F.interpolate(pixels, (h // 2, w // 2), mode="bilinear",
                                                     align_corners=False, antialias=True),
                                       (h, w), mode="bilinear", align_corners=False)
            else:
                pixels = (pixels + 0.05 * torch.randn(pixels.shape, generator=generator)).clamp(0, 1)
            yield normalize_clip(pixels), labels

    rows = {}

    def add(name, data):
        scores = study.scores(state, data)
        rows[name] = {"fpr": float((scores >= state["threshold"]).float().mean()),
                      "samples": len(scores)}
    add("in_distribution", study.collect("test"))
    for transformation in transform_names:
        add(transformation, study.collect("test", loader=corrupt(transformation), cache=False))
    for other in ("cifar_10", "stl_10", "tiny_imagenet"):
        if other != study.dataset:
            _, _, loader, _ = load_dataset_deterministic(
                other, study.preprocess, test.batch_size)
            add(other, study.collect("test", loader=loader, cache=False))
    return {"pgd_validation_threshold": state["threshold"], "clean_only": rows}


def latency(study):
    one_view_indices = (*range(40), 42)
    full = study.fit()
    one_view = study.fit(variant="one_view", indices=one_view_indices)
    def predictor(state, extractor):
        network, center, invstd = study.detector(state)
        def predict(images):
            with amp_context(study.device):
                x = extractor.phi(images)
                if state["indices"] is not None:
                    x = x[:, state["indices"]]
                return network((x - center) * invstd)
        return predict

    def msp(images):
        with amp_context(study.device):
            z = F.normalize(study.model.encode_image(images).float(), dim=1)
            return ((z @ study.text.T) * study.model.logit_scale.exp()).float().softmax(1).amax(1)

    geometry = GeometryComparison(study, "pgd")
    bank = geometry.state["reference"].to(study.device)
    mean = geometry.state["mean"].to(study.device)
    inverse = geometry.state["inverse"].to(study.device)
    k = geometry.settings["KNN"]["k"]
    bandwidth = geometry.settings["KDE"]["bandwidth"]

    def embedding(images):
        with amp_context(study.device):
            return F.normalize(study.model.encode_image(images).float(), dim=1)

    def nearest(images):
        return torch.cdist(embedding(images), bank).topk(k, largest=False).values.mean(1)

    def mahalanobis(images):
        delta = embedding(images) - mean
        return ((delta @ inverse) * delta).sum(1)

    def kde(images):
        distances = torch.cdist(embedding(images), bank)
        return -torch.logsumexp(-distances.square() / (2 * bandwidth**2), dim=1)

    loader = study.clean["test"]
    timings = measure(study.device, loader, {
        "msp": msp, "KNN": nearest, "Mahalanobis": mahalanobis, "KDE": kde,
        "one_view": predictor(one_view, study.feature_extractor(one_view=True)),
        "four_views": predictor(full, study.feature_extractor()),
    })
    clean, adv = study.collect("test"), study.collect("test", "pgd")
    return {"device": str(study.device),
            "device_name": torch.cuda.get_device_name(study.device) if study.device.type == "cuda" else "CPU",
            "batch_size": 1, "timings": timings,
            "pgd": {"one_view": study.evaluate(one_view, clean, adv),
                    "four_views": study.evaluate(full, clean, adv)}}


def submitted_matrix(study):
    clean = study.collect("test")
    val_clean = study.collect("val", raw=True)
    standard = {}
    msp = {}
    cross = {}
    pgd = study.fit()
    for attack in SUBMITTED_ATTACKS:
        state = pgd if attack == "pgd" else study.fit(attack)
        attacked = study.collect("test", attack)
        paired = study.paired_metrics(clean, attacked)
        standard[attack] = study.evaluate(state, clean, attacked, paired)
        if attack != "pgd":
            cross[attack] = study.evaluate(pgd, clean, attacked, paired)
        threshold, sign = calibrate(confidence(study, val_clean),
                                    confidence(study, study.collect("val", attack, raw=True)),
                                    orient=True)
        msp[attack] = scored_metrics(sign * confidence(study, clean),
                                     sign * confidence(study, attacked),
                                     threshold, paired[1])
        msp[attack]["score_direction"] = sign
    return {"standard": standard, "pgd_transfer": cross, "msp": msp,
            "autoattack_tiny_protocol": "submitted_iterative_fallback"
            if study.dataset == "tiny_imagenet" else "standard_ensemble"}


def transfer(study, attacks):
    state = study.fit()
    clean = study.collect("test")
    return {attack: study.evaluate(state, clean, study.collect("test", attack))
            for attack in attacks}


def controlled(study, inputs=None):
    clean = study.collect("test")
    rows = {}
    for attack in ("pgd", "cw", "flow"):
        geometry = GeometryComparison(study, attack)
        state = study.fit(attack)
        if inputs is None:
            attacked = study.collect("test", attack)
            paired = study.paired_metrics(clean, attacked)
            rows[attack] = {"response_profile": study.evaluate(state, clean, attacked, paired),
                            **geometry.compare(clean, attacked, paired[1])}
        else:
            rows[attack] = {}
            for name in ("response_profile", "KNN", "Mahalanobis", "KDE", "LID"):
                path = replay_path(inputs, f"detector_aware_{attack}", study.dataset,
                                   study.name, study.seed, detector=name)
                loader, provenance = replay_loader(study, path)
                attacked = study.collect("test", loader=loader, cache=False)
                paired = study.paired_metrics(clean, attacked)
                metrics = (study.evaluate(state, clean, attacked, paired)
                           if name == "response_profile" else
                           geometry.compare(clean, attacked, paired[1], name)[name] | paired[0])
                rows[attack][name] = metrics | {"provenance": provenance}
    return rows


def required_inputs(kind, job, inputs):
    dataset, model, seed = (job[k] for k in ("dataset", "model", "seed"))
    if kind == "universal_replay":
        return [replay_path(inputs, "universal", dataset, model, seed)]
    if kind == "vqa_replay":
        return [replay_path(inputs, "vqa", "vizwiz", "SmolVLM-500M-Instruct", seed)]
    if kind == "controlled_detector_replay":
        return [replay_path(inputs, f"detector_aware_{attack}", dataset, model, seed, detector=name)
                for attack in ("pgd", "cw", "flow")
                for name in ("response_profile", "KNN", "Mahalanobis", "KDE", "LID")]
    return []


def run_job(job, output, inputs):
    kind = job["kind"]
    paths = required_inputs(kind, job, inputs)
    missing = [path for path in paths if not path.is_file() or not path.with_suffix(".json").is_file()]
    if missing:
        raise InputsMissing(f"{len(missing)} missing replay pair(s), starting at {missing[0]}")
    # The large text-embedding table makes this checkpoint much heavier.
    min_free_mib = (24 if job["model"] == MODERN else 8) * 1024
    device = get_device(min_free_mib=min_free_mib)
    study = Study(job, output, device)
    if kind in ("vqa", "vqa_replay"):
        from review_vqa import vqa
        rows = vqa(study, paths[0] if paths else None)
    elif kind == "universal_replay":
        loader, provenance = replay_loader(study, paths[0])
        rows = study.evaluate(study.fit(), study.collect("test"),
                              study.collect("test", loader=loader, cache=False))
        rows["provenance"] = provenance
    else:
        experiments = {
            "feature_ablation": feature_ablation,
            "prompt_sensitivity": prompt_sensitivity,
            "modern_backbone": lambda s: transfer(s, ("pgd", "mifgsm", "flow", "autoattack_full")),
            "defense_comparison": defense_comparison,
            "alternate_encoder": lambda s: transfer(s, ("pgd", "mifgsm", "autoattack_full")),
            "distribution_shift": distribution_shift,
            "latency": latency,
            "submitted_matrix": submitted_matrix,
            "component_and_minimum_norm": lambda s: transfer(s, ("fmn_l2", "autoattack_full", *COMPONENTS)),
            "controlled_comparison": controlled,
            "controlled_detector_replay": lambda s: controlled(s, inputs),
        }
        rows = experiments[kind](study)
    (study.root / "split.json").write_text(json.dumps(study.manifest, indent=2), encoding="utf-8")
    return {"metrics": rows, "split_sizes": {key: len(loader.dataset)
                                             for key, loader in study.clean.items()},
            "pretrained": study.pretrained, "model_revision": study.model_revision}
