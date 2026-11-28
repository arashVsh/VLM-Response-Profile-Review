"""Use the frozen response-profile detector as an input gate for generative VQA."""
import hashlib
import json
import re

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from benchmark_samples import load_replay
from geometry_baselines import detection_metrics

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
DATASET_ID = "lmms-lab-encoder/VizWiz-VQA"
IMAGE_SIDE = 384


def normalize_answer(text):
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(word for word in text.split() if word not in {"a", "an", "the"})


def consensus(answer, references):
    value = normalize_answer(answer)
    matches = [normalize_answer(ref) == value for ref in references]
    return float(np.mean([min((sum(matches) - match) / 3, 1) for match in matches]))


@torch.inference_mode()
def score_answers(model, processor, study, images, items, memo):
    predictions = []
    memo.mkdir(parents=True, exist_ok=True)
    for image, item in tqdm(zip(images, items), total=len(items), desc="VQA decoding"):
        question = item["question"]
        fingerprint = hashlib.sha256(image.tobytes() + question.encode("utf-8")).hexdigest()
        path = memo / (fingerprint + ".json")
        if path.is_file():
            answer = json.loads(path.read_text(encoding="utf-8"))
        else:
            messages = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": question + "\nAnswer briefly."},
            ]}]
            prompt = processor.apply_chat_template(messages, add_generation_prompt=True,
                                                   tokenize=False)
            inputs = processor(text=prompt, images=[image], return_tensors="pt")
            inputs = inputs.to(study.device)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
            tokens = model.generate(**inputs, max_new_tokens=24, do_sample=False)
            answer = processor.decode(tokens[0, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(answer), encoding="utf-8")
            temporary.replace(path)
        predictions.append(consensus(answer, item["answers"]))
    return torch.tensor(predictions)


def gated_utility(accuracy, scores, threshold):
    accepted = scores < threshold
    return {
        "samples": len(scores),
        "ungated_accuracy": float(accuracy.mean()),
        "coverage": float(accepted.float().mean()),
        "accepted_accuracy": float(accuracy[accepted].mean()) if accepted.any() else None,
        "answer_utility": float((accuracy * accepted).mean()),
    }


def vqa(study, replay=None):
    from datasets import load_dataset
    from transformers import AutoModelForImageTextToText, AutoProcessor

    data = load_dataset(DATASET_ID, split="val")
    generator = torch.Generator().manual_seed(study.seed + 10000)
    indices = torch.randperm(len(data), generator=generator)[:len(data) // 10].tolist()
    records = [data[index] for index in indices]
    if any(not record["answers"] for record in records):
        raise ValueError("VQA sample has no human reference answers")
    clean = [record["image"].convert("RGB").resize((IMAGE_SIDE, IMAGE_SIDE), Image.Resampling.BICUBIC)
             for record in records]
    images = {"clean": clean}
    provenance = None
    if replay:
        pixels, provenance = load_replay(replay, indices, (3, IMAGE_SIDE, IMAGE_SIDE))
        arrays = (pixels.permute(0, 2, 3, 1) * 255).round().byte().numpy()
        images["perturbed"] = [Image.fromarray(array) for array in arrays]

    state = study.fit()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    dtype = torch.bfloat16 if study.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=dtype).to(study.device).eval()
    result = {"model": MODEL_ID, "dataset": DATASET_ID, "data_fraction": 0.10,
              "split": "val", "indices": indices, "detector_training_dataset": study.dataset,
              "metric": "case/punctuation-normalized VQA consensus",
              "threshold": state["threshold"], "provenance": provenance}
    scores_by_kind = {}
    answers_by_kind = {}
    for key, condition in images.items():
        loader = DataLoader([(study.preprocess(image), 0) for image in condition],
                            batch_size=study.clean["test"].batch_size)
        features = study.collect("test", loader=loader, cache=False)
        scores = study.scores(state, features)
        accuracy = score_answers(model, processor, study, condition, records,
                                 study.root / "vqa_generation")
        scores_by_kind[key] = scores
        answers_by_kind[key] = accuracy
        result[key] = gated_utility(accuracy, scores, state["threshold"])
    if replay:
        result["detection"] = detection_metrics(scores_by_kind["clean"],
                                                 scores_by_kind["perturbed"], state["threshold"])
        successful = answers_by_kind["clean"].ge(0.99) & answers_by_kind["perturbed"].eq(0)
        initially_correct = int(answers_by_kind["clean"].ge(0.99).sum())
        result["attack_success_rate"] = int(successful.sum()) / initially_correct if initially_correct else None
        result["success_definition"] = "full clean consensus to zero perturbed consensus"
    return result
