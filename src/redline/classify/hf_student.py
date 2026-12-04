"""Transformer student: DeBERTa-v3 classification head, or a 7-8B decoder with LoRA/QLoRA.

Requires `pip install -e .[nlp]` and ideally a GPU. Trains on the teacher-labeled parquet
written by the pipeline (data/lake/labels_teacher.parquet), never on the gold set.

    python -m redline.classify.hf_student --base microsoft/deberta-v3-base --epochs 3
    python -m redline.classify.hf_student --base Qwen/Qwen2.5-7B --lora --qlora --epochs 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from redline.classify.baselines import label_index, model_input
from redline.taxonomy import CHANGE_CLASSES


def train(base: str, data: Path, out: Path, epochs: int, lora: bool, qlora: bool,
          lr: float, batch: int) -> None:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    df = pd.read_parquet(data)
    df["input"] = [model_input(c, s, t) for c, s, t in zip(df.change_type, df.section, df.text, strict=True)]
    df["labels"] = label_index(df["label"])
    ds = Dataset.from_pandas(df[["input", "labels"]]).train_test_split(test_size=0.1, seed=0)

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs: dict = {"num_labels": len(CHANGE_CLASSES)}
    if qlora:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForSequenceClassification.from_pretrained(base, **kwargs)
    model.config.pad_token_id = tok.pad_token_id
    if lora or qlora:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

        if qlora:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
                                                 lora_dropout=0.05, target_modules="all-linear"))
        model.print_trainable_parameters()

    def tokenize(b):
        return tok(b["input"], truncation=True, max_length=384)

    ds = ds.map(tokenize, batched=True, remove_columns=["input"])

    def metrics(p):
        from sklearn.metrics import f1_score

        return {"macro_f1": f1_score(p.label_ids, np.argmax(p.predictions, -1), average="macro")}

    args = TrainingArguments(output_dir=str(out), num_train_epochs=epochs, learning_rate=lr,
                             per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
                             eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                             metric_for_best_model="macro_f1", bf16=torch.cuda.is_available(),
                             report_to=["mlflow"] if _has("mlflow") else [])
    Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["test"],
            data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics).train()
    model.save_pretrained(out / "final")
    tok.save_pretrained(out / "final")


def _has(mod: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(mod) is not None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="microsoft/deberta-v3-base")
    ap.add_argument("--data", type=Path, default=Path("data/lake/labels_teacher.parquet"))
    ap.add_argument("--out", type=Path, default=Path("data/models/hf_student"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--qlora", action="store_true")
    a = ap.parse_args()
    train(a.base, a.data, a.out, a.epochs, a.lora, a.qlora, a.lr, a.batch)


if __name__ == "__main__":
    main()
