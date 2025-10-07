# Copyright 2025 Cisco Systems, Inc. and its affiliates
#
# SPDX-License-Identifier: Apache-2.0
import torch
import random
import logging
from sklearn.metrics import average_precision_score
from sentence_transformers.cross_encoder import CrossEncoder
import os

# Change directory
os.chdir("/teamspace/studios/this_studio/secure_modern_bert")
from dataset_org import Eval_ContrastiveDataset
from sklearn.metrics import average_precision_score
import numpy as np
from sentence_transformers.cross_encoder import CrossEncoder

# Ensure all inputs are strings
def safe_pairs(s1_list, s2_list, dummy="this is a dummy"):
    pairs = []
    for a, b in zip(s1_list, s2_list):
        a = str(a) if a is not None else dummy
        b = str(b) if b is not None else dummy
        pairs.append((a, b))
    return pairs

# Compute NDCG@k for a single query
def ndcg_at_k(labels, scores, k=None):
    labels = np.array(labels)
    scores = np.array(scores)
    if k is None:
        k = len(labels)
    order = np.argsort(scores)[::-1][:k]
    gains = 2 ** labels[order] - 1
    discounts = np.log2(np.arange(2, len(gains) + 2))
    dcg = np.sum(gains / discounts)
    ideal_order = np.argsort(labels)[::-1][:k]
    ideal_gains = 2 ** labels[ideal_order] - 1
    ideal_dcg = np.sum(ideal_gains / discounts)
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0

# Compute mAP, Recall@1, NDCG, and MRR with dynamic negatives
def compute_metrics_with_negatives(model, dataset, n_negatives=5, batch_size=64, device="cuda"):
    model.eval()
    all_labels = []
    all_scores = []
    recall_hits = 0
    ndcg_list = []
    mrr_total = 0

    sentences_pool = dataset["sentence2"]

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start:start+batch_size]
            batch_inputs = []
            batch_labels = []

            for q, p in zip(batch["sentence1"], batch["sentence2"]):
                q = str(q)
                p = str(p)

                # Positive first
                batch_inputs.append((q, p))
                batch_labels.append(1)

                # Sample negatives
                negatives = random.sample(sentences_pool, n_negatives)
                for neg in negatives:
                    if neg != p:
                        batch_inputs.append((q, str(neg)))
                        batch_labels.append(0)

            # Predict scores
            scores = model.predict(batch_inputs, convert_to_tensor=True).cpu().numpy()
            all_scores.extend(scores)
            all_labels.extend(batch_labels)

            # Metrics per query

            idx = 0
            for _ in range(len(batch["sentence1"])):
                query_scores = scores[idx:idx+n_negatives+1]
                query_labels = batch_labels[idx:idx+n_negatives+1]

                # Recall@1
                if query_scores.argmax() == 0:
                    recall_hits += 1

                # NDCG
                ndcg_list.append(ndcg_at_k(query_labels, query_scores))

                # MRR: only compute if positive exists
                query_labels_arr = np.array(query_labels)
                if 1 in query_labels_arr:
                    ranks = np.argsort(query_scores)[::-1]
                    positive_rank = np.where(query_labels_arr[ranks] == 1)[0][0] + 1
                    mrr_total += 1 / positive_rank
                else:
                    logging.warning("No positive label found for this query, skipping MRR.")
                
                idx += n_negatives + 1

    mAP = average_precision_score(all_labels, all_scores)
    recall_at_1 = recall_hits / len(dataset)
    ndcg = np.mean(ndcg_list)
    mrr = mrr_total / len(dataset)

    return {"mAP": mAP, "Recall@1": recall_at_1, "NDCG": ndcg, "MRR": mrr}

# Evaluate multiple models
def evaluate_models_with_negatives(model_paths, dataset, n_negatives=5, batch_size=64, device="cuda"):
    results = []
    for path in model_paths:
        logging.info(f"Loading model: {path}")
        model = CrossEncoder(path, device=device)
        metrics = compute_metrics_with_negatives(model, dataset,
                                                n_negatives=n_negatives,
                                                batch_size=batch_size,
                                                device=device)
        results.append({
            "model": path,
            **metrics
        })
    results = sorted(results, key=lambda x: x["mAP"], reverse=True)
    return results
# ------------------- Example usage -------------------
if __name__ == "__main__":
    from dataset_org import Eval_ContrastiveDataset
    from datasets import Dataset

    # Load positive pairs
    pair_list = Eval_ContrastiveDataset().txt_data
    s1 = [str(p[0]) for p in pair_list]
    s2 = [str(p[1]) for p in pair_list]
    labels = [1.0]*len(pair_list)

    eval_dataset = Dataset.from_dict({
        "sentence1": s1,
        "sentence2": s2,
        "label": labels
    })

    model_paths = [
        "CiscoAITeam/SecureBERT2.0-cross_encoder",
        "cross-encoder/ms-marco-MiniLM-L2-v2",
        "cross-encoder/ms-marco-TinyBERT-L2-v2",
        "cross-encoder/ms-marco-MiniLM-L4-v2",
        "BAAI/bge-reranker-base",
        "BAAI/bge-reranker-large",
        "cross-encoder/ms-marco-MiniLM-L6-v2",

    ]

    comparison = evaluate_models_with_negatives(model_paths,
                                                eval_dataset,
                                                n_negatives=10,
                                                batch_size=20)
    for r in comparison:
        print(f"Model: {r['model']}, mAP: {r['mAP']:.4f}, Recall@1: {r['Recall@1']:.4f}, NDCG: {r['NDCG']:.4f}, MRR: {r['MRR']:.4f}")

