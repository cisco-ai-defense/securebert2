# Copyright 2025 Cisco Systems, Inc. and its affiliates
# SPDX-License-Identifier: Apache-2.0
import torch
import random
import logging
from sklearn.metrics import average_precision_score
from sentence_transformers.cross_encoder import CrossEncoder
import os
torch.set_float32_matmul_precision('high')
# Change directory
os.chdir("/teamspace/studios/this_studio/secure_modern_bert")
from dataset_org import Eval_ContrastiveDataset
import torch
import random
import logging
import numpy as np
from sklearn.metrics import average_precision_score
from sentence_transformers import SentenceTransformer, util
import os

torch.set_float32_matmul_precision('high')

# ------------------- Helpers -------------------
def safe_list(strings, dummy="this is a dummy"):
    return [str(s) if s is not None else dummy for s in strings]

def ndcg_at_k(relevances, k=None):
    relevances = np.asarray(relevances)[:k]
    if relevances.size == 0:
        return 0.0
    dcg = np.sum((2 ** relevances - 1) / np.log2(np.arange(2, relevances.size + 2)))
    ideal_relevances = np.sort(relevances)[::-1]
    idcg = np.sum((2 ** ideal_relevances - 1) / np.log2(np.arange(2, ideal_relevances.size + 2)))
    return dcg / idcg if idcg > 0 else 0.0

# ------------------- Main evaluation -------------------
def compute_ir_metrics_biencoder(model, dataset, n_negatives=5, batch_size=64, device="cuda"):
    """
    Compute mAP, Recall@1, NDCG, and MRR for a bi-encoder
    dataset: dict with 'sentence1', 'sentence2', 'label' (all positives)
    n_negatives: number of negatives per positive
    """
    model.eval()
    all_labels = []
    all_scores = []
    recall_hits = 0
    ndcg_list = []
    mrr_total = 0

    # Pre-encode the pool of candidates ONCE (GPU)
    sentences_pool = safe_list(dataset["sentence2"])
    pool_embeddings = model.encode(sentences_pool, convert_to_tensor=True, device=device, batch_size=batch_size)

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start:start+batch_size]
            q_list = safe_list(batch["sentence1"])
            pos_list = safe_list(batch["sentence2"])

            # Encode queries in batch
            query_embeddings = model.encode(q_list, convert_to_tensor=True, device=device, batch_size=batch_size)

            for i, (q_emb, pos) in enumerate(zip(query_embeddings, pos_list)):
                # Pick negatives from the pool
                neg_indices = random.sample(range(len(sentences_pool)), n_negatives)
                candidates = [pos] + [sentences_pool[idx] for idx in neg_indices]

                # Encode candidates (fast lookup from pre-encoded pool)
                pos_idx = sentences_pool.index(pos)
                cand_indices = [pos_idx] + neg_indices
                cand_emb = pool_embeddings[cand_indices]

                # Compute cosine similarities on GPU
                sims = util.cos_sim(q_emb, cand_emb).squeeze(0)

                labels = [1] + [0]*n_negatives
                all_scores.extend(sims.tolist())
                all_labels.extend(labels)

                # Recall@1
                if sims.argmax().item() == 0:
                    recall_hits += 1

                # NDCG
                ndcg_list.append(ndcg_at_k(labels))

                # MRR
                ranks = torch.argsort(sims, descending=True).cpu().numpy()
                positive_rank = np.where(np.array(labels)[ranks] == 1)[0][0] + 1
                mrr_total += 1 / positive_rank

    mAP = average_precision_score(all_labels, all_scores)
    recall_at_1 = recall_hits / len(dataset)
    ndcg = np.mean(ndcg_list)
    mrr = mrr_total / len(dataset)

    return {"mAP": mAP, "Recall@1": recall_at_1, "NDCG": ndcg, "MRR": mrr}

def evaluate_biencoder_models_ir(model_paths, dataset, n_negatives=5, batch_size=64, device="cuda"):
    results = []
    for path in model_paths:
        print(f"Loading bi-encoder model: {path}")
        model = SentenceTransformer(path, device=device)
        metrics = compute_ir_metrics_biencoder(model, dataset,
                                            n_negatives=n_negatives,
                                            batch_size=batch_size,
                                            device=device)
        results.append({"model": path, **metrics})
        print(f"Model: {path}, mAP: {metrics['mAP']:.4f}, Recall@1: {metrics['Recall@1']:.4f}, "
            f"NDCG: {metrics['NDCG']:.4f}, MRR: {metrics['MRR']:.4f}")
        print("-"*50)

    return sorted(results, key=lambda x: x["mAP"], reverse=True)

# ------------------- Example usage -------------------
if __name__ == "__main__":
    from dataset_org import Eval_ContrastiveDataset
    from datasets import Dataset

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
        "CiscoAITeam/SecureBERT2.0-biencoder"
        "krlng/sts-GBERT-bi-encoder", 
        "sentence-transformers/all-MiniLM-L6-v2", 
        "sentence-transformers/all-MiniLM-L12-v2", 
        "basel/ATTACK-BERT"
    ]

    comparison = evaluate_biencoder_models_ir(model_paths,
                                            eval_dataset,
                                            n_negatives=10,
                                            batch_size=64,  # bigger batch for GPU
                                            device="cuda")
    for r in comparison:
        print(f"Model: {r['model']}, mAP: {r['mAP']:.4f}, Recall@1: {r['Recall@1']:.4f}, "
            f"NDCG: {r['NDCG']:.4f}, MRR: {r['MRR']:.4f}")
