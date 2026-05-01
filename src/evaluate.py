from __future__ import annotations

import argparse
from typing import Dict, Iterable, List, Sequence

import numpy as np
import sacrebleu
import torch
from bert_score import score as bert_score
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from src.dataset import build_image_processor, build_tokenizer, load_coco_urdu
from src.inference import UrduCaptionGenerator


def compute_text_metrics(predictions: Sequence[str], references: Sequence[Sequence[str]]) -> Dict[str, float]:
    primary_refs = [refs[0] for refs in references]
    bleu = sacrebleu.corpus_bleu(predictions, [primary_refs]).score
    chrf = sacrebleu.corpus_chrf(predictions, [primary_refs]).score

    try:
        from nltk.translate.meteor_score import meteor_score

        meteor_values = [
            meteor_score([ref.split() for ref in refs], pred.split())
            for pred, refs in zip(predictions, references)
        ]
        meteor = float(np.mean(meteor_values))
    except Exception:
        meteor = float("nan")

    try:
        from pycocoevalcap.cider.cider import Cider

        gts = {i: list(refs) for i, refs in enumerate(references)}
        res = {i: [pred] for i, pred in enumerate(predictions)}
        cider, _ = Cider().compute_score(gts, res)
    except Exception:
        cider = float("nan")

    _, _, f1 = bert_score(
        list(predictions),
        primary_refs,
        model_type="bert-base-multilingual-cased",
        lang="ur",
        verbose=False,
    )

    return {
        "bleu": float(bleu),
        "meteor": float(meteor),
        "cider": float(cider),
        "bertscore_f1": float(f1.mean().item()),
        "chrf": float(chrf),
    }


def compute_clip_score(
    images: Sequence[Image.Image],
    captions: Sequence[str],
    model_name: str = "openai/clip-vit-base-patch32",
    device: str | None = None,
) -> float:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()

    scores: List[float] = []
    with torch.no_grad():
        for image, caption in zip(images, captions):
            inputs = processor(
                text=[caption],
                images=image.convert("RGB"),
                return_tensors="pt",
                padding=True,
            ).to(device)
            image_features = model.get_image_features(pixel_values=inputs["pixel_values"])
            text_features = model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            scores.append(float((image_features * text_features).sum(dim=-1).item()))
    return float(np.mean(scores))


def evaluate_checkpoint(
    checkpoint_path: str,
    split: str = "validation",
    max_samples: int | None = None,
    batch_clip: bool = False,
) -> Dict[str, float]:
    dataset_dict = load_coco_urdu()
    if split not in dataset_dict and split == "validation" and "val" in dataset_dict:
        split = "val"
    dataset = dataset_dict[split]
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    generator = UrduCaptionGenerator.from_checkpoint(checkpoint_path)
    predictions: List[str] = []
    references: List[List[str]] = []
    images: List[Image.Image] = []

    for sample in dataset:
        image = sample["image"].convert("RGB")
        predictions.append(generator.generate(image))
        references.append(sample["annotations"]["translated_captions"])
        images.append(image)

    metrics = compute_text_metrics(predictions, references)
    metrics["clip_score"] = compute_clip_score(images, predictions) if batch_clip else float("nan")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/best_checkpoint")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--clip-score", action="store_true")
    args = parser.parse_args()
    metrics = evaluate_checkpoint(args.checkpoint, args.split, args.max_samples, args.clip_score)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
