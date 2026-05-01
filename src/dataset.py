from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from datasets import DatasetDict, load_dataset
from PIL import Image
from transformers import AutoTokenizer, ViTImageProcessor


DATASET_NAME = "umairhassan02/urdu-translated-coco-captions-subset"
TOKENIZER_NAME = "facebook/mbart-large-50"
IMAGE_PROCESSOR_NAME = "google/vit-base-patch16-224"
URDU_LANG = "ur_PK"


def load_coco_urdu(dataset_name: str = DATASET_NAME, cache_dir: Optional[str] = None) -> DatasetDict:
    """Load the COCO-Urdu HuggingFace dataset."""
    return load_dataset(dataset_name, cache_dir=cache_dir)


def build_tokenizer(model_name: str = TOKENIZER_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.src_lang = URDU_LANG
    tokenizer.tgt_lang = URDU_LANG
    return tokenizer


def build_image_processor(model_name: str = IMAGE_PROCESSOR_NAME) -> ViTImageProcessor:
    return ViTImageProcessor.from_pretrained(model_name)


def _pick_urdu_caption(sample: Dict[str, Any], training: bool = True) -> str:
    captions = sample.get("annotations", {}).get("translated_captions", [])
    if not captions:
        raise ValueError("Sample is missing annotations.translated_captions")
    return random.choice(captions) if training else captions[0]


class CocoUrduCaptionDataset(torch.utils.data.Dataset):
    """PyTorch wrapper that returns one image and one Urdu caption per item."""

    def __init__(self, hf_dataset, training: bool = True):
        self.dataset = hf_dataset
        self.training = training

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.dataset[idx]
        image = sample["image"]
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        return {
            "image": image.convert("RGB"),
            "caption": _pick_urdu_caption(sample, training=self.training),
            "all_captions": sample["annotations"]["translated_captions"],
        }


@dataclass
class UrduCaptionDataCollator:
    tokenizer: Any
    image_processor: Any
    max_target_length: int = 64
    label_pad_token_id: int = -100

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        images = [feature["image"] for feature in features]
        captions = [feature["caption"] for feature in features]

        pixel_batch = self.image_processor(images=images, return_tensors="pt")
        token_batch = self.tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=self.max_target_length,
            return_tensors="pt",
        )

        labels = token_batch["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = self.label_pad_token_id

        return {
            "pixel_values": pixel_batch["pixel_values"],
            "labels": labels,
            "decoder_attention_mask": token_batch["attention_mask"],
        }


def make_datasets(dataset_name: str = DATASET_NAME, cache_dir: Optional[str] = None):
    dataset = load_coco_urdu(dataset_name=dataset_name, cache_dir=cache_dir)
    validation_key = "validation" if "validation" in dataset else "val"
    return {
        "train": CocoUrduCaptionDataset(dataset["train"], training=True),
        "validation": CocoUrduCaptionDataset(dataset[validation_key], training=False),
    }
