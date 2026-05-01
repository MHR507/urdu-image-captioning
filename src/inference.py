from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

import torch
from PIL import Image
from transformers import AutoTokenizer, ViTImageProcessor, VisionEncoderDecoderModel


URDU_LANG = "ur_PK"
DEFAULT_CHECKPOINT = "models/local_best_checkpoint"


@dataclass
class UrduCaptionGenerator:
    model: VisionEncoderDecoderModel
    tokenizer: Any
    image_processor: Any
    device: str
    max_length: int = 64
    num_beams: int = 4

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str = DEFAULT_CHECKPOINT,
        device: Optional[str] = None,
        max_length: int = 40,
        num_beams: int = 3,
    ) -> "UrduCaptionGenerator":
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        tokenizer.src_lang = URDU_LANG
        tokenizer.tgt_lang = URDU_LANG
        image_processor = ViTImageProcessor.from_pretrained(checkpoint_path)
        model = VisionEncoderDecoderModel.from_pretrained(checkpoint_path).to(device)
        model.eval()
        return cls(model, tokenizer, image_processor, device, max_length, num_beams)

    @property
    def urdu_token_id(self) -> int:
        return self.tokenizer.lang_code_to_id[URDU_LANG]

    def generate(self, image: Image.Image) -> str:
        image = image.convert("RGB")
        inputs = self.image_processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                pixel_values=pixel_values,
                max_length=self.max_length,
                min_length=5,
                num_beams=self.num_beams,
                decoder_start_token_id=self.urdu_token_id,
                forced_bos_token_id=self.urdu_token_id,
                no_repeat_ngram_size=3,
                repetition_penalty=1.15,
                early_stopping=True,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_generator(checkpoint_path: str = DEFAULT_CHECKPOINT) -> UrduCaptionGenerator:
    return UrduCaptionGenerator.from_checkpoint(checkpoint_path)


def generate_caption(image: Image.Image, checkpoint_path: str = DEFAULT_CHECKPOINT) -> str:
    return get_generator(checkpoint_path).generate(image)
