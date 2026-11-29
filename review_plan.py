"""Deterministic review experiment plan, including the server partition."""
from itertools import product

SEEDS = (44, 43, 42)
DATASETS = ("cifar_10", "stl_10", "tiny_imagenet")
MODELS = ("ViT-B-16", "ViT-B-32", "convnext_base_w")
MODERN = "ViT-H-14-worldwide"
MODERN_REVISION = "quickgelu"
SIGLIP = "ViT-B-16-SigLIP2"
QUICKGELU = "ViT-B-16-quickgelu"
STAGES = (
    ("A", "feature_ablation", ("cifar_10",), MODELS[:1]),
    ("A", "prompt_sensitivity", ("cifar_10",), MODELS[:1]),
    ("A", "modern_backbone", DATASETS, (MODERN,)),
    ("A", "universal_replay", DATASETS, MODELS[:1]),
    ("B", "defense_comparison", DATASETS, MODELS[:1]),
    ("B", "alternate_encoder", ("cifar_10", "stl_10"), (SIGLIP,)),
    ("B", "distribution_shift", DATASETS, MODELS[:1]),
    ("B", "vqa", ("cifar_10",), MODELS[:1]),
    ("B", "vqa_replay", ("cifar_10",), MODELS[:1]),
    ("C", "latency", ("cifar_10", "stl_10"), MODELS[:1]),
    ("D", "submitted_matrix", DATASETS, MODELS),
    ("D", "component_and_minimum_norm", DATASETS, MODELS[:1]),
    ("D", "controlled_comparison", ("cifar_10", "stl_10"), (QUICKGELU,)),
    ("D", "controlled_detector_replay", ("cifar_10", "stl_10"), (QUICKGELU,)),
)
# Same combinations stay on one machine across review stages so model-specific
# checkpoints and split-level feature caches can be reused.
def owner(dataset, model, seed):
    model_order = (*MODELS, MODERN, QUICKGELU, SIGLIP)
    index = DATASETS.index(dataset) + model_order.index(model) + SEEDS.index(seed)
    if model == QUICKGELU and dataset == "cifar_10":
        index += 1
    if (dataset, model, seed) in {
        ("stl_10", "ViT-B-32", 42),
        ("tiny_imagenet", "convnext_base_w", 44),
    }:
        index += 1
    return ("tsai", "cic")[index % 2]


def make_plan(server="all"):
    jobs = []
    for reviewer, kind, datasets, models in STAGES:
        for seed, dataset, model in product(SEEDS, datasets, models):
            shard = owner(dataset, model, seed)
            if server in ("all", shard):
                jobs.append({
                    "reviewer": reviewer, "kind": kind, "dataset": dataset,
                    "model": model, "seed": seed, "shard": shard,
                    "data_fraction": 0.10, "protocol_version": 1,
                })
    return jobs


def job_key(job):
    return "/".join(str(job[k]) for k in ("reviewer", "kind", "dataset", "model", "seed"))
