# Copyright 2025 Cisco Systems, Inc. and its affiliates
#
# SPDX-License-Identifier: Apache-2.0

# torchrun --nproc_per_node=8 ./CrossEncoder_train.py
import os
import logging
import traceback
from datasets import Dataset
import torch
import gc
from sklearn.metrics import average_precision_score

from sentence_transformers.cross_encoder import (
    CrossEncoder,
    CrossEncoderModelCardData,
    CrossEncoderTrainer,
    CrossEncoderTrainingArguments,
)

from sentence_transformers.cross_encoder.losses import CachedMultipleNegativesRankingLoss


def prepare_cross_encoder_dataset(pair_list, test_size=0.05, seed=42):
    s1 = [str(p[0]) if p and p[0] is not None else "this is a dummy" for p in pair_list]
    s2 = [str(p[1]) if p and p[1] is not None else "this is a dummy" for p in pair_list]
    labels = [1.0] * len(pair_list)

    dataset = Dataset.from_dict({
        "sentence1": s1,
        "sentence2": s2,
        "label": labels
    })

    dataset_split = dataset.train_test_split(test_size=test_size, seed=seed)
    return dataset_split["train"], dataset_split["test"]


def compute_map_recall1(model, dataset, batch_size=64, device="cuda"):
    """
    Computes mAP and Recall@1 for a CrossEncoder model on a dataset
    dataset must have: 'sentence1', 'sentence2', 'label'
    """
    model.eval()
    all_labels = []
    all_scores = []

    # Helper to ensure strings
    def safe_pairs(s1_list, s2_list):
        pairs = []
        for a, b in zip(s1_list, s2_list):
            if a is not None and b is not None:
                pairs.append((str(a), str(b)))
        return pairs

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start:start+batch_size]
            s1 = batch["sentence1"]
            s2 = batch["sentence2"]
            labels = batch["label"]

            inputs = safe_pairs(s1, s2)
            if not inputs:
                continue  # skip empty batch
            scores = model.predict(inputs, convert_to_tensor=True).cpu().numpy()
            
            # Make sure labels align
            all_labels.extend([1.0]*len(scores))
            all_scores.extend(scores)

    # mAP
    mAP = average_precision_score(all_labels, all_scores)

    # Recall@1
    recall_at_1 = float(sum([s == max(all_scores) for s in all_scores])) / len(all_labels)

    return {"mAP": mAP, "Recall@1": recall_at_1}

def train_cross_encoder():
    gc.collect()
    torch.cuda.empty_cache()

    logging.basicConfig(
        format="%(asctime)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO
    )

    # -------------------------------
    # 1. Load local model
    # -------------------------------
    model_name = "CiscoAITeam/SecureBERT2.0-base"
    train_batch_size = 20
    num_epochs = 10
    num_rand_negatives = 10

    model = CrossEncoder(
        model_name,
        max_length=1024,
        model_card_data=CrossEncoderModelCardData(
            language="en",
            license="apache-2.0",
            model_name="SecureBERT 2.0 Cross-Encoder fine-tuned",
        ),
    )
    logging.info(f"Model max length: {model.max_length}")
    logging.info(f"Model num labels: {model.num_labels}")

    # -------------------------------
    # 2. Prepare dataset
    # -------------------------------
    from dataset_org import ContrastiveLearningDataset
    pair_list = ContrastiveLearningDataset().txt_data
    train_dataset, eval_dataset = prepare_cross_encoder_dataset(pair_list, test_size=0.2, seed=12)
    logging.info(f"Train size: {len(train_dataset)}, Eval size: {len(eval_dataset)}")

    # -------------------------------
    # 3. Loss
    # -------------------------------
    loss = CachedMultipleNegativesRankingLoss(
        model=model,
        num_negatives=num_rand_negatives,
        mini_batch_size=24,
    )

    # -------------------------------
    # 4. Training arguments
    # -------------------------------
    run_name = "reranker-securebert2"
    args = CrossEncoderTrainingArguments(
        output_dir=f"securebert2/{run_name}",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=train_batch_size,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        fp16=False,
        bf16=True,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=5,
        logging_steps=100,
        logging_first_step=True,
        run_name=run_name,
        seed=12,
        dataloader_drop_last=True,
        load_best_model_at_end=True,
    )

    # -------------------------------
    # 5. Trainer
    # -------------------------------
    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=loss,
        
    )

    # Patch trainer to print mAP and Recall@1 after each evaluation
    original_evaluate = trainer.evaluate

    def evaluate_with_metrics(*args_eval, **kwargs_eval):
        result = original_evaluate(*args_eval, **kwargs_eval)
        metrics = compute_map_recall1(model, eval_dataset, batch_size=train_batch_size)
        logging.info(f"Eval Metrics: mAP={metrics['mAP']:.4f}, Recall@1={metrics['Recall@1']:.4f}")
        return result

    trainer.evaluate = evaluate_with_metrics

    trainer.train()

    # -------------------------------
    # 6. Save final model
    # -------------------------------
    final_output_dir = f"securebert2/{run_name}/final"
    model.save_pretrained(final_output_dir)


if __name__ == "__main__":
    train_cross_encoder()
