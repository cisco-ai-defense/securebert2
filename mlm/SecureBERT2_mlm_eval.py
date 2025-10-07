# Copyright 2025 Cisco Systems, Inc. and its affiliates
#
# SPDX-License-Identifier: Apache-2.0
from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch

def evaluate_mlm_models(sentences, ground_truths, model_ids, top_k=5):
    """
    Evaluate MLM accuracy for multiple BERT-like models and return predictions.

    Args:
        sentences (list[str]): Sentences containing one [MASK] token each.
        ground_truths (list[str]): Ground-truth words for the masked token.
        model_ids (list[str]): List of model checkpoint IDs (e.g., ['bert-base-uncased']).
        top_k (int): Consider prediction correct if ground truth is in top_k predictions.

    Returns:
        dict: {
            model_id: {
                "accuracy": float,
                "predictions": list[list[str]]  # top_k predictions per sentence
            }
        }
    """
    assert len(sentences) == len(ground_truths), "Sentences and ground_truths must match in length."
    
    results = {}

    for model_id in model_ids:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForMaskedLM.from_pretrained(model_id)
        model.eval()

        correct = 0
        all_predictions = []

        if model_id == "ehsanaghaei/SecureBERT":
            # SecureBERT uses a different mask token
            samples = [sent.replace("[MASK]", "<mask>") for sent in sentences]
        else:
            samples = sentences

        for sent, truth in zip(samples, ground_truths):
            inputs = tokenizer(sent, return_tensors="pt")
            mask_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]

            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits

            mask_logits = logits[0, mask_index, :]
            top_preds = torch.topk(mask_logits, top_k, dim=-1).indices.squeeze(0)
            predicted_tokens = [tokenizer.decode([idx]).strip() for idx in top_preds]

            all_predictions.append(predicted_tokens)

            if truth.lower() in [p.lower() for p in predicted_tokens]:
                correct += 1

        accuracy = correct / len(sentences)
        results[model_id] = {
            "accuracy": accuracy,
            "predictions": all_predictions
        }

        print(f"{model_id}: {accuracy*100:.2f}% accuracy (top-{top_k})")

    return results

if __name__ == "__main__":
    sentences = [
        "The attacker gained access through a [MASK] vulnerability.",
        "Users should always enable [MASK] authentication for better security.",
        "The malicious [MASK] was detected by the intrusion detection system.",
        "The ransomware encrypted all [MASK] on the server.",
        "A strong [MASK] policy helps prevent brute-force attacks."
    ]

    ground_truths = ["software", "multi-factor", "payload", "files", "password"]

    model_ids = [
        "CiscoAITeam/SecureBERT2.0-base",
        "answerdotai/ModernBERT-base",
        "ehsanaghaei/SecureBERT",
        
    ]

    results = evaluate_mlm_models(sentences, ground_truths, model_ids, top_k=5)
    print(results)

