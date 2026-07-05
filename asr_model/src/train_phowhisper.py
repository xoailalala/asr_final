import argparse
import inspect
import re
from io import BytesIO
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_from_disk
from jiwer import wer
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT / "../models/pretrained/local_phowhisper_base"
DEFAULT_DATASET_PATH = ROOT / "../data/local_vivos_dataset"
DEFAULT_LEARNING_RATE = 1e-5
CHARS_TO_IGNORE = r'[,\?.!;:\"“%‘”\-]'


class DataCollatorSpeechSeq2SeqWithPadding:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        audio_features = [
            {"input_features": item["input_features"]} for item in features
        ]
        batch = self.processor.feature_extractor.pad(
            audio_features, return_tensors="pt"
        )

        label_features = [{"input_ids": item["labels"]} for item in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )
        decoder_start_token_id = self.processor.tokenizer.bos_token_id
        if (labels[:, 0] == decoder_start_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune local PhoWhisper on VIVOS.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--output-dir", default="../models/checkpoints/phowhisper-vivos-vi")
    return parser.parse_args()


def interval_argument_name():
    parameters = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    return "eval_strategy" if "eval_strategy" in parameters else "evaluation_strategy"


def trainer_processor_argument(processor):
    parameters = inspect.signature(Seq2SeqTrainer.__init__).parameters
    key = "processing_class" if "processing_class" in parameters else "tokenizer"
    return {key: processor}


def prepare_dataset(dataset_path, processor):
    dataset = load_from_disk(str(dataset_path))
    dataset = dataset.cast_column("audio", Audio(decode=False))

    def encode(example):
        audio = example["audio"]
        source = BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"]
        samples, sampling_rate = sf.read(
            source, dtype="float32", always_2d=False
        )
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if sampling_rate != 16000:
            samples = librosa.resample(
                samples, orig_sr=sampling_rate, target_sr=16000
            )
            sampling_rate = 16000
        text = re.sub(CHARS_TO_IGNORE, "", example["sentence"]).lower().strip()
        example["input_features"] = processor.feature_extractor(
            samples, sampling_rate=sampling_rate
        ).input_features[0]
        example["labels"] = processor.tokenizer(text).input_ids
        return example

    print("Extracting Whisper log-Mel features and tokenizing transcripts...")
    return dataset.map(
        encode,
        remove_columns=dataset["train"].column_names,
        num_proc=4,
    )


def load_local_processor(model_path):
    required = ("config.json", "preprocessor_config.json")
    missing = [name for name in required if not (model_path / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"PhoWhisper directory {model_path} is incomplete; missing: {missing}"
        )
    return WhisperProcessor.from_pretrained(
        str(model_path),
        language="vi",
        task="transcribe",
        local_files_only=True,
    )


def main():
    args = parse_args()
    args.model_path = args.model_path.resolve()
    args.dataset_path = args.dataset_path.resolve()
    processor = load_local_processor(args.model_path)
    encoded_data = prepare_dataset(args.dataset_path, processor)
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor)
    def compute_metrics(prediction):
        pred_ids = prediction.predictions
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
        label_ids = prediction.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_text = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_text = processor.tokenizer.batch_decode(
            label_ids, skip_special_tokens=True
        )
        return {"wer": wer(label_text, pred_text)}

    run_dir = Path(args.output_dir) / f"lr_{args.learning_rate:g}"
    print(f"Starting PhoWhisper; checkpoints: {run_dir}")
    model = WhisperForConditionalGeneration.from_pretrained(
        str(args.model_path), local_files_only=True
    )
    model.config.use_cache = False
    model.generation_config.language = "vi"
    model.generation_config.task = "transcribe"

    training_kwargs = {
        "output_dir": str(run_dir),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": min(args.batch_size, 8),
        "auto_find_batch_size": True,
        "gradient_accumulation_steps": 1,
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "warmup_steps": 500,
        "fp16": torch.cuda.is_available(),
        "gradient_checkpointing": True,
        "predict_with_generate": True,
        "generation_max_length": 225,
        "save_strategy": "steps",
        "save_steps": 500,
        "eval_steps": 500,
        "logging_steps": 100,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "wer",
        "greater_is_better": False,
        interval_argument_name(): "steps",
    }
    training_args = Seq2SeqTrainingArguments(**training_kwargs)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=encoded_data["train"],
        eval_dataset=encoded_data["test"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        ],
        **trainer_processor_argument(processor),
    )
    trainer.train()
    trainer.save_model(run_dir / "best_model")
    processor.save_pretrained(run_dir / "best_model")


if __name__ == "__main__":
    main()
