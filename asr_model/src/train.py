import argparse
import gc
import inspect
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from jiwer import wer
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

from architecture import VietnameseWav2Vec2CTC
from dataset import VietnameseASRDataset


DEFAULT_LEARNING_RATE = 1e-5
ROOT = Path(__file__).resolve().parent


class DataCollatorCTCWithPadding:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        input_features = [{"input_values": item["input_values"]} for item in features]
        label_features = [{"input_ids": item["labels"]} for item in features]

        batch = self.processor.pad(input_features, padding=True, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(
            label_features, padding=True, return_tensors="pt"
        )
        batch["labels"] = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        return batch


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Wav2Vec2 on VIVOS.")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--output-dir", default="../models/checkpoints/wav2vec2-vivos-vi")
    parser.add_argument(
        "--skip-phowhisper",
        action="store_true",
        help="Only train Wav2Vec2 instead of continuing with PhoWhisper.",
    )
    return parser.parse_args()


def interval_argument_name():
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    return "eval_strategy" if "eval_strategy" in parameters else "evaluation_strategy"


def trainer_processor_argument(processor):
    parameters = inspect.signature(Trainer.__init__).parameters
    key = "processing_class" if "processing_class" in parameters else "tokenizer"
    return {key: processor.feature_extractor}


def main():
    args = parse_args()
    print("Initializing data pipeline...")
    encoded_data, processor = VietnameseASRDataset().load_and_prepare()
    data_collator = DataCollatorCTCWithPadding(processor)
    def compute_metrics(prediction):
        pred_ids = np.argmax(prediction.predictions, axis=-1)
        label_ids = prediction.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_text = processor.batch_decode(pred_ids)
        label_text = processor.batch_decode(label_ids, group_tokens=False)
        return {"wer": wer(label_text, pred_text)}

    run_dir = Path(args.output_dir) / f"lr_{args.learning_rate:g}"
    print(f"Starting Wav2Vec2; checkpoints: {run_dir}")
    model = VietnameseWav2Vec2CTC(
        vocab_size=len(processor.tokenizer),
        pad_token_id=processor.tokenizer.pad_token_id
    ).model
    training_kwargs = {
        "output_dir": str(run_dir),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": min(args.batch_size, 8),
        "auto_find_batch_size": True,
        "gradient_accumulation_steps": 1,
        "num_train_epochs": args.epochs,
        "fp16": torch.cuda.is_available(),
        "save_strategy": "steps",
        "save_steps": 500,
        "eval_steps": 500,
        "logging_steps": 100,
        "learning_rate": args.learning_rate,
        "warmup_steps": 500,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "wer",
        "greater_is_better": False,
        interval_argument_name(): "steps",
    }
    training_args = TrainingArguments(**training_kwargs)
    trainer = Trainer(
        model=model,
        data_collator=data_collator,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=encoded_data["train"],
        eval_dataset=encoded_data["test"],
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        ],
        **trainer_processor_argument(processor),
    )
    trainer.train()
    trainer.save_model(run_dir / "best_model")
    processor.save_pretrained(run_dir / "best_model")

    del trainer, model, encoded_data, data_collator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not args.skip_phowhisper:
        print("Wav2Vec2 finished. Starting PhoWhisper...")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "train_phowhisper.py"),
                "--learning-rate",
                str(args.learning_rate),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--early-stopping-patience",
                str(args.early_stopping_patience),
            ],
            check=True,
            cwd=ROOT,
        )


if __name__ == "__main__":
    main()
