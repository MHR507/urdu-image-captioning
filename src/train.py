from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np
import sacrebleu
import yaml
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

from src.dataset import (
    DATASET_NAME,
    URDU_LANG,
    UrduCaptionDataCollator,
    build_image_processor,
    build_tokenizer,
    make_datasets,
)
from src.model import build_model


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_compute_metrics(tokenizer):
    def compute_metrics(eval_preds):
        predictions, labels = eval_preds
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        bleu = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels]).score
        return {"bleu": bleu}

    return compute_metrics


def build_training_args(args_kwargs: Dict[str, Any]) -> Seq2SeqTrainingArguments:
    try:
        return Seq2SeqTrainingArguments(**args_kwargs)
    except TypeError as exc:
        message = str(exc)
        if "evaluation_strategy" in message:
            args_kwargs["eval_strategy"] = args_kwargs.pop("evaluation_strategy")
            return build_training_args(args_kwargs)
        if "save_only_model" in message:
            args_kwargs.pop("save_only_model", None)
            return build_training_args(args_kwargs)
        if "save_safetensors" in message:
            args_kwargs.pop("save_safetensors", None)
            return build_training_args(args_kwargs)
        raise


def train(config_path: str = "configs/config.yaml", resume_from_checkpoint: str | None = None):
    config = load_config(config_path)
    data_config = config["data"]
    model_config = config["model"]
    train_config = config["training"]

    tokenizer = build_tokenizer(model_config["decoder_name"])
    tokenizer.src_lang = URDU_LANG
    tokenizer.tgt_lang = URDU_LANG
    image_processor = build_image_processor(model_config["encoder_name"])
    datasets = make_datasets(
        dataset_name=data_config.get("dataset_name", DATASET_NAME),
        cache_dir=data_config.get("cache_dir"),
    )
    max_train_samples = data_config.get("max_train_samples")
    max_eval_samples = data_config.get("max_eval_samples")
    if max_train_samples:
        datasets["train"].dataset = datasets["train"].dataset.select(
            range(min(max_train_samples, len(datasets["train"].dataset)))
        )
    if max_eval_samples:
        datasets["validation"].dataset = datasets["validation"].dataset.select(
            range(min(max_eval_samples, len(datasets["validation"].dataset)))
        )

    model = build_model(
        encoder_name=model_config["encoder_name"],
        decoder_name=model_config["decoder_name"],
        tokenizer_name=model_config["decoder_name"],
        gradient_checkpointing=train_config.get("gradient_checkpointing", True),
    )

    output_dir = Path(train_config["output_dir"])
    best_dir = Path(train_config["best_model_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir.parent.mkdir(parents=True, exist_ok=True)

    args_kwargs = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": train_config["train_batch_size"],
        "per_device_eval_batch_size": train_config["eval_batch_size"],
        "learning_rate": float(train_config["learning_rate"]),
        "num_train_epochs": train_config["num_train_epochs"],
        "predict_with_generate": True,
        "generation_max_length": train_config["generation_max_length"],
        "fp16": train_config.get("fp16", True),
        "gradient_accumulation_steps": train_config.get("gradient_accumulation_steps", 1),
        "evaluation_strategy": "epoch",
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": train_config.get("logging_steps", 50),
        "save_total_limit": train_config.get("save_total_limit", 2),
        "save_safetensors": train_config.get("save_safetensors", True),
        "save_only_model": train_config.get("save_only_model", False),
        "load_best_model_at_end": True,
        "metric_for_best_model": "bleu",
        "greater_is_better": True,
        "report_to": train_config.get("report_to", "none"),
        "remove_unused_columns": False,
        "dataloader_num_workers": train_config.get("dataloader_num_workers", 0),
    }
    if train_config.get("eval_strategy"):
        args_kwargs["evaluation_strategy"] = train_config["eval_strategy"]
    if train_config.get("save_strategy"):
        args_kwargs["save_strategy"] = train_config["save_strategy"]
    if train_config.get("eval_steps"):
        args_kwargs["eval_steps"] = train_config["eval_steps"]
    if train_config.get("save_steps"):
        args_kwargs["save_steps"] = train_config["save_steps"]
    args = build_training_args(args_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": args,
        "train_dataset": datasets["train"],
        "eval_dataset": datasets["validation"],
        "data_collator": UrduCaptionDataCollator(
            tokenizer=tokenizer,
            image_processor=image_processor,
            max_target_length=data_config["max_target_length"],
        ),
        "tokenizer": tokenizer,
        "compute_metrics": build_compute_metrics(tokenizer),
    }
    try:
        trainer = Seq2SeqTrainer(**trainer_kwargs)
    except TypeError:
        trainer_kwargs["processing_class"] = trainer_kwargs.pop("tokenizer")
        trainer = Seq2SeqTrainer(**trainer_kwargs)

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    image_processor.save_pretrained(str(best_dir))
    return trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--resume_from_checkpoint", default=None)
    args = parser.parse_args()
    train(args.config, resume_from_checkpoint=args.resume_from_checkpoint)


if __name__ == "__main__":
    main()
