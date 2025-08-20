# SecureBERT 2.0: An Enhanced Encoder-Based Domain-Specific Language Model
This model has been built on top of an existing open source model – SecureBERT – and it is the version 2.0 officially released by Cisco. We are aiming to contribute to the cybersecurity and AI research community by advancing state-of-the-art methods, enabling transparency, and fostering collaboration. This allows practitioners, researchers, and organizations to build upon our work, accelerate innovation, and collectively strengthen defenses against emerging cyber threats.

Weights for each task are currently saved on Google Drive. Deployment to Hugging Face is planned after approval:

[Google Drive Link](https://drive.google.com/drive/folders/1RQkuU-kLtAb1VOuvqNvANv99OR6KFwNC?usp=share_link)

---

## Filepaths in Lightning AI

- **Vulnerability Classification:**  
  `secure_modern_bert/sentiment_classif/checkpoint_epoch_10.pth`

- **Cross Encoder:**  
  `secure_modern_bert/embedding_sim_weights/checkpoint_epoch_9.pth`

- **Dual Encoder:**  
  `secure_modern_bert/modernbert_dual_encoder_mnr/model.safetensors`

- **MLM (base model):**  
  `secure_modern_bert/final_base_modernsecurebert_pths/checkpoint_epoch_20.pth`

- **NER (without test set augmentation):**  
  `secure_modern_bert/final_ner_original/without_test/checkpoint_epoch_20.pth`

- **NER (all possible training data):**  
  `secure_modern_bert/final_ner_original/take_2/checkpoint_epoch_20.pth`

---

## Dataset Scripts

- **`dataset.py`** – Global dataset loader.  
- **`cont_load.py` & `primus_load.py`** – Load all datasets from HuggingFace Hub to local disk.  

> All scripts include `if __name__ == "__main__"`.

---

## Training and Evaluation Scripts

### MLM / Base Model
- **`train.py`** – Train MLM (SecureBERT 2.0) starting from ModernBert.  
- **`code_mlm_eval.py`** – Code MLM evaluation for SecureBERT 2.0.  
- **`SecureBert2_mlm_eval.py`** – Evaluation (`Verbs.csv` and `Object_pred.csv`) for SecureBERT 2.0.  
- **`SecureBert_mlm_eval.py`** – Evaluation (`Verbs.csv` and `Object_pred.csv`) for original SecureBERT.  
- **`run_modernbert.py`** – Single-instance inference for SecureBERT 2.0 MLM.  

### BiEncoder
- **`BiEncoder_train.py`** – Train BiEncoder model.  
- **`BiEncoder_eval.py`** – Evaluation for BiEncoder downstream task.  

### CrossEncoder
- **`CrossEncoder_train.py`** – Train CrossEncoder model.  
- **`CrossEncoder_eval.py`** – Evaluation for CrossEncoder downstream task.  
- **`CrossEncoder_infer.py`** – Single-instance inference for CrossEncoder.  

### NER
- **`NER_train.py`** – Train NER downstream task.  
- **`NER_eval.py`** – Evaluation for NER downstream task.  
- **`NER_infer.py`** – Single-instance inference for NER.  

### Code Vulnerability
- **`vuln_sentiment_train.py`** – Train Code Vulnerability downstream task.  
- **`CodeVuln_eval.py`** – Code vulnerability evaluation.  
- **`CodeVuln_infer.py`** – Single-instance inference for code vulnerability.  
