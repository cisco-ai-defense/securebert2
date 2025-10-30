# Copyright 2025 Cisco Systems, Inc. and its affiliates
# SPDX-License-Identifier: Apache-2.0
# torchrun --nproc_per_node=8 ert/BiEncoder_train.py

import os
import logging
import gc
import torch
from datasets import Dataset
from sklearn.metrics import average_precision_score
from sentence_transformers import SentenceTransformer, LoggingHandler, InputExample, losses
from sentence_transformers.evaluation import SentenceEvaluator

# ------------------------------- # Helper Functions # -------------------------------

def prepare_bi_encoder_dataset(pair_list, test_size=0.05, seed=42):
    """Prepare train and eval datasets for bi-encoder."""
    examples = []
    for p in pair_list:
        s1 = str(p[0]) if p and p[0] is not None else "this is a dummy"
        s2 = str(p[1]) if p and p[1] is not None else "this is a dummy"
        examples.append(InputExample(texts=[s1, s2], label=1.0))

    import random
    random.seed(seed)
    random.shuffle(examples)
    split_idx = int(len(examples) * (1 - test_size))
    return examples[:split_idx], examples[split_idx:]

def compute_map_recall1_bi_encoder(model, dataset, batch_size=64, device="cuda"):
    """Compute mAP and Recall@1 for bi-encoder embeddings."""
    model.eval()
    all_labels = []
    all_scores = []
    embeddings1 = []
    embeddings2 = []

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start:start+batch_size]
            texts1 = [ex.texts[0] for ex in batch]
            texts2 = [ex.texts[1] for ex in batch]

            emb1 = model.encode(texts1, convert_to_tensor=True, device=device)
            emb2 = model.encode(texts2, convert_to_tensor=True, device=device)

            embeddings1.append(emb1)
            embeddings2.append(emb2)
            all_labels.extend([1.0]*len(texts1))

    embeddings1 = torch.cat(embeddings1)
    embeddings2 = torch.cat(embeddings2)

    # Cosine similarity
    scores = torch.nn.functional.cosine_similarity(embeddings1, embeddings2).cpu().numpy()
    all_scores.extend(scores)

    # mAP
    mAP = average_precision_score(all_labels, all_scores)
    # Recall@1
    recall_at_1 = float(sum([s == max(all_scores) for s in all_scores])) / len(all_labels)

    return {"mAP": mAP, "Recall@1": recall_at_1}

# ------------------------------- # Custom Evaluator # -------------------------------

class BiEncoderMAPRecallEvaluator(SentenceEvaluator):
    def __init__(self, eval_dataset, batch_size=64, device="cuda", name="bi_encoder_eval"):
        self.eval_dataset = eval_dataset
        self.batch_size = batch_size
        self.device = device
        self.name = name

    def __call__(self, model, output_path=None, epoch=-1, steps=-1):
        metrics = compute_map_recall1_bi_encoder(
            model, self.eval_dataset, batch_size=self.batch_size, device=self.device
        )
        logging.info(
            f"Eval (epoch={epoch}, step={steps}) "
            f"mAP={metrics['mAP']:.4f}, Recall@1={metrics['Recall@1']:.4f}"
        )
        return metrics["mAP"]

# ------------------------------- # Training # -------------------------------

def train_bi_encoder():
    gc.collect()
    torch.cuda.empty_cache()

    logging.basicConfig(
        format="%(asctime)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO
    )

    # ------------------------------- # 1. Load local model # -------------------------------
    model_name = "CiscoAITeam/SecureBERT2.0-biencoder"
    train_batch_size = 32
    num_epochs = 20
    from sentence_transformers import SentenceTransformer, models
    from transformers import AutoModel, AutoTokenizer

    word_embedding_model = models.Transformer("CiscoAITeam/SecureBERT2.0-biencoder")
    pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension(), pooling_mode_mean_tokens=True)
    model = SentenceTransformer(modules=[word_embedding_model, pooling_model], device="cuda")

    # model = SentenceTransformer(model_name, device="cuda")
    logging.info(f"Model loaded: {model_name}")

    # ------------------------------- # 2. Prepare dataset # -------------------------------
    from dataset_org import ContrastiveLearningDataset
    pair_list = ContrastiveLearningDataset().txt_data
    train_examples, eval_examples = prepare_bi_encoder_dataset(pair_list, test_size=0.2, seed=12)
    logging.info(f"Train size: {len(train_examples)}, Eval size: {len(eval_examples)}")

    # ------------------------------- # 3. Loss # -------------------------------
    loss = losses.MultipleNegativesRankingLoss(model=model)

    # ------------------------------- # 4. Training arguments # -------------------------------
    output_dir = "securebert2/bi_encoder"
    warmup_steps = int(len(train_examples) * num_epochs / train_batch_size * 0.1)

    # ------------------------------- # 5. Custom Evaluator # -------------------------------
    evaluator = BiEncoderMAPRecallEvaluator(
        eval_dataset=eval_examples,
        batch_size=train_batch_size,
        device="cuda"
    )
    from torch.utils.data import DataLoader

    train_dataloader = DataLoader(train_examples, batch_size=train_batch_size, shuffle=True)
    train_objectives = [(train_dataloader, loss)]

    # ------------------------------- # 6. Train # -------------------------------
    model.fit(
        train_objectives=train_objectives,
        evaluator=evaluator,
        epochs=num_epochs,
        evaluation_steps=500,
        output_path=output_dir,
        save_best_model=True,
        warmup_steps=warmup_steps,
        optimizer_params={'lr': 2e-5, 'eps': 1e-8},
        show_progress_bar=True,
    )

    # ------------------------------- # 7. Compute final mAP/Recall@1 on eval set # -------------------------------
    metrics = compute_map_recall1_bi_encoder(model, eval_examples, batch_size=train_batch_size, device="cuda")
    logging.info(f"Final Eval Metrics: mAP={metrics['mAP']:.4f}, Recall@1={metrics['Recall@1']:.4f}")

    # ------------------------------- # 8. Save final model # -------------------------------
    final_output_dir = os.path.join(output_dir, "final")
    model.save(final_output_dir)
    logging.info(f"Final model saved to {final_output_dir}")


if __name__ == "__main__":
    train_bi_encoder()
