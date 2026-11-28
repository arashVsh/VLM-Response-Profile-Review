"""Ordinary PGD-calibrated embedding baselines with unseen-attack evaluation."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve



BASELINE_NAMES = ("KNN", "Mahalanobis", "KDE", "LID")
GEOMETRY_BASELINE_VERSION = 1


@dataclass(frozen=True)
class GeometryBaselineConfig:
    version: int = GEOMETRY_BASELINE_VERSION
    reference_samples: int = 5000
    score_chunk_size: int = 256
    covariance_shrinkage: float = 0.20
    covariance_ridge: float = 1e-3
    knn_candidates: tuple = (5, 10, 20, 50)
    lid_candidates: tuple = (5, 10, 20, 50)
    kde_bandwidths: tuple = (0.05, 0.1, 0.2, 0.5)


def fit_geometry_state(reference, cfg, device):
    reference = reference.to(device)
    mean = reference.mean(0)
    centered = reference - mean
    covariance = centered.T @ centered / len(reference)
    covariance = (
        (1 - cfg.covariance_shrinkage) * covariance
        + cfg.covariance_shrinkage * torch.diag(covariance.diag())
        + cfg.covariance_ridge
        * torch.eye(covariance.shape[0], device=device, dtype=covariance.dtype)
    )
    inverse = torch.linalg.inv(covariance)
    return {"reference": reference.cpu(), "mean": mean.cpu(),
            "inverse": inverse.cpu()}


def _key(name, value=None):
    return name if value is None else f"{name}:{value:g}"


@torch.no_grad()
def calculate_candidate_scores(embeddings, state, cfg, device, selection=None):
    """Calculate all validation candidates or only the frozen selected candidates."""
    reference = state["reference"].to(device)
    mean = state["mean"].to(device)
    inverse = state["inverse"].to(device)
    if selection is None:
        knn_values = cfg.knn_candidates
        lid_values = cfg.lid_candidates
        kde_values = cfg.kde_bandwidths
    else:
        knn_values = (selection["KNN"]["k"],)
        lid_values = (selection["LID"]["k"],)
        kde_values = (selection["KDE"]["bandwidth"],)
    knn_values = tuple(min(int(k), len(reference)) for k in knn_values)
    lid_values = tuple(min(int(k), len(reference)) for k in lid_values)
    maximum_k = max((*knn_values, *lid_values))
    keys = (["Mahalanobis"]
            + [_key("KNN", k) for k in knn_values]
            + [_key("LID", k) for k in lid_values]
            + [_key("KDE", bandwidth) for bandwidth in kde_values])
    values = {key: [] for key in keys}
    for start in range(0, len(embeddings), cfg.score_chunk_size):
        z = embeddings[start:start + cfg.score_chunk_size].to(device)
        delta = z - mean
        values["Mahalanobis"].append(
            torch.einsum("bi,ij,bj->b", delta, inverse, delta).cpu())
        distances_squared = (
            z.square().sum(1, keepdim=True)
            + reference.square().sum(1).unsqueeze(0)
            - 2 * z @ reference.T
        ).clamp_min(1e-12)
        nearest = distances_squared.topk(maximum_k, largest=False).values.sqrt()
        for k in knn_values:
            values[_key("KNN", k)].append(nearest[:, :k].mean(1).cpu())
        for k in lid_values:
            distances = nearest[:, :k]
            denominator = torch.log(
                (distances / distances[:, -1:].clamp_min(1e-12)).clamp_min(1e-12)
            ).sum(1).clamp_max(-1e-6)
            values[_key("LID", k)].append((-k / denominator).cpu())
        for bandwidth in kde_values:
            score = (-torch.logsumexp(
                -distances_squared / (2 * float(bandwidth) ** 2), dim=1)
                     + math.log(len(reference)))
            values[_key("KDE", bandwidth)].append(score.cpu())
    return {key: torch.cat(parts) for key, parts in values.items()}


def detection_metrics(clean_scores, adversarial_scores, threshold):
    scores = torch.cat([clean_scores, adversarial_scores]).numpy()
    labels = np.concatenate([
        np.zeros(len(clean_scores), dtype=np.int64),
        np.ones(len(adversarial_scores), dtype=np.int64),
    ])
    predictions = scores >= threshold
    fpr, tpr, _ = roc_curve(labels, scores)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "tpr@5%fpr": float(tpr[fpr <= 0.05].max()),
    }


def select_threshold(clean_scores, adversarial_scores):
    scores = torch.cat([clean_scores, adversarial_scores]).numpy()
    labels = np.concatenate([
        np.zeros(len(clean_scores), dtype=np.int64),
        np.ones(len(adversarial_scores), dtype=np.int64),
    ])
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(f1.argmax())])


def choose_baselines(clean_candidates, pgd_candidates, cfg):
    families = {
        "KNN": [_key("KNN", k) for k in cfg.knn_candidates],
        "Mahalanobis": ["Mahalanobis"],
        "KDE": [_key("KDE", bandwidth) for bandwidth in cfg.kde_bandwidths],
        "LID": [_key("LID", k) for k in cfg.lid_candidates],
    }
    selected = {}
    for name, candidate_keys in families.items():
        best_key = max(
            candidate_keys,
            key=lambda key: detection_metrics(
                clean_candidates[key], pgd_candidates[key], 0.0)["roc_auc"],
        )
        threshold = select_threshold(clean_candidates[best_key],
                                     pgd_candidates[best_key])
        item = {"score_key": best_key, "threshold": threshold}
        if name in {"KNN", "LID"}:
            item["k"] = int(best_key.split(":", 1)[1])
        if name == "KDE":
            item["bandwidth"] = float(best_key.split(":", 1)[1])
        selected[name] = item
    return selected
