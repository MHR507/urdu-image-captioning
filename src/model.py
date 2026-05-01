from __future__ import annotations

from typing import Optional

from transformers import AutoTokenizer, VisionEncoderDecoderModel


ENCODER_NAME = "google/vit-base-patch16-224"
DECODER_NAME = "facebook/mbart-large-50"
URDU_LANG = "ur_PK"


def get_urdu_token_id(tokenizer) -> int:
    if not hasattr(tokenizer, "lang_code_to_id") or URDU_LANG not in tokenizer.lang_code_to_id:
        raise ValueError(f"Tokenizer does not expose lang_code_to_id['{URDU_LANG}']")
    return tokenizer.lang_code_to_id[URDU_LANG]


def build_model(
    encoder_name: str = ENCODER_NAME,
    decoder_name: str = DECODER_NAME,
    tokenizer_name: str = DECODER_NAME,
    gradient_checkpointing: bool = True,
) -> VisionEncoderDecoderModel:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.src_lang = URDU_LANG
    tokenizer.tgt_lang = URDU_LANG
    urdu_token_id = get_urdu_token_id(tokenizer)

    model = VisionEncoderDecoderModel.from_encoder_decoder_pretrained(
        encoder_name,
        decoder_name,
        encoder_use_safetensors=True,
        decoder_use_safetensors=True,
    )
    model.config.decoder_start_token_id = urdu_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    model.generation_config.decoder_start_token_id = urdu_token_id
    model.generation_config.forced_bos_token_id = urdu_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.max_length = 64
    model.generation_config.num_beams = 4
    model.generation_config.early_stopping = True
    model.generation_config.no_repeat_ngram_size = 3

    if gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable()
        model.decoder.gradient_checkpointing_enable()

    return model


def load_checkpoint(checkpoint_path: str, device: Optional[str] = None) -> VisionEncoderDecoderModel:
    model = VisionEncoderDecoderModel.from_pretrained(checkpoint_path)
    if device:
        model.to(device)
    model.eval()
    return model
