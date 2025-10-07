# Copyright 2025 Cisco Systems, Inc. and its affiliates
#
# SPDX-License-Identifier: Apache-2.0
import torch
import tqdm
from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification
from datasets import load_dataset
from seqeval.metrics import classification_report

def evaluate_model_on_dataset(model_id, device="cuda:0"):
    max_seq_length = 1024
    batch_size = 8

    print(f"\nEvaluating model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    raw_dataset = load_dataset("bnsapa/cybersecurity-ner")
    label_list = raw_dataset["train"].features["ner_tags"].feature.names
    num_labels = len(label_list)
    id2label = {i: label for i, label in enumerate(label_list)}
    label2id = {label: i for i, label in enumerate(label_list)}

    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(
            examples["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=max_seq_length
        )
        labels = []
        for i, ner_tags_for_example in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            current_labels = []
            previous_word_idx = None
            for word_idx in word_ids:
                if word_idx is None:
                    current_labels.append(-100)
                elif word_idx != previous_word_idx:
                    current_labels.append(ner_tags_for_example[word_idx])
                else:
                    current_labels.append(-100)
                previous_word_idx = word_idx
            labels.append(current_labels)

        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    processed_test_dataset = raw_dataset["test"].map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=raw_dataset["test"].column_names
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    test_dataloader = torch.utils.data.DataLoader(
        processed_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=data_collator
    )

    model = AutoModelForTokenClassification.from_pretrained(
        model_id,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id
    )
    model.to(device)
    model.eval()

    all_predictions = []
    all_true_labels = []

    progress_bar = tqdm.tqdm(test_dataloader, desc="Evaluating")
    with torch.no_grad():
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1)

            predictions = predictions.cpu().numpy()
            labels = labels.cpu().numpy()

            for pred_seq, true_seq in zip(predictions, labels):
                true_labels_filtered = []
                predictions_filtered = []
                for p, t in zip(pred_seq, true_seq):
                    if t != -100:
                        true_labels_filtered.append(id2label[t])
                        predictions_filtered.append(id2label[p])
                all_true_labels.append(true_labels_filtered)
                all_predictions.append(predictions_filtered)

    report = classification_report(all_true_labels, all_predictions, digits=4)
    print(f"\nClassification Report for {model_id}:\n{report}")

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Provide your list of Hugging Face model IDs or local paths here
    model_list = [
        "/teamspace/studios/this_studio/secure_modern_bert/Models/ner",
        "Cyber-ThreaD/SecureBERT-CyNER"
        # Add more models as needed
    ]

    for model_id in model_list:
        evaluate_model_on_dataset(model_id, device=device)
