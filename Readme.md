# 🧠 LLM Fine-Tuning & Preference Alignment

A practical end-to-end repository for **Large Language Model (LLM) fine-tuning and alignment**, covering instruction tuning with **Supervised Fine-Tuning (SFT)** and preference-based alignment techniques including **DPO, ORPO, and RLHF**.

The goal of this project is to understand how pretrained language models can be adapted to follow instructions, generate higher-quality responses, and align their behavior with human preferences.

---

## 🚀 Project Overview

Modern LLMs typically go through multiple stages before becoming useful conversational assistants:

```text
Pretrained LLM
      │
      ▼
┌─────────────────────┐
│ Instruction Tuning  │
│       (SFT)         │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Preference Alignment│
│ DPO / ORPO / RLHF   │
└──────────┬──────────┘
           │
           ▼
     Aligned LLM
```

This repository explores each stage practically, from dataset preparation and tokenization to training, evaluation, and model comparison.

---

# 📚 Topics Covered

## 1. Supervised Fine-Tuning (SFT)

**Supervised Fine-Tuning** adapts a pretrained language model using instruction-response pairs.

### Example

```text
Instruction:
Explain what Docker is.

Response:
Docker is a containerization platform that packages
applications and their dependencies into isolated containers.
```

### SFT Pipeline

```text
Base Model
    │
    ▼
Instruction Dataset
    │
    ▼
Data Formatting
    │
    ▼
Tokenization
    │
    ▼
Supervised Fine-Tuning
    │
    ▼
Instruction-Tuned Model
```

### Key Concepts

* Instruction-response datasets
* Prompt formatting
* Tokenization
* Causal Language Modeling
* Training loss
* Evaluation
* Checkpointing
* Model inference
* Parameter-efficient fine-tuning
* LoRA / PEFT
* Quantization

---

# 2. Preference Alignment

SFT teaches a model **how to answer instructions**, but it does not necessarily teach the model which answer is **better** when multiple responses are possible.

Preference alignment addresses this problem.

Example:

```text
Question:
Explain recursion.

Response A:
Recursion is a programming technique where a function
calls itself until a base condition is reached.

Response B:
Recursion is when code does something repeatedly.
```

A preference dataset can indicate:

```text
Chosen Response → A
Rejected Response → B
```

The model can then be optimized to prefer responses similar to the chosen answer.

---

# 3. Direct Preference Optimization (DPO)

**DPO** aligns a language model directly using preference pairs without explicitly training a separate reward model.

### DPO Dataset

```json
{
  "prompt": "Explain machine learning.",
  "chosen": "Machine learning is a field of AI...",
  "rejected": "Machine learning is just programming..."
}
```

### DPO Pipeline

```text
Prompt
  │
  ├──────────────► Chosen Response
  │
  └──────────────► Rejected Response
                       │
                       ▼
                  DPO Training
                       │
                       ▼
                 Aligned Model
```

### Advantages

* Relatively simple training pipeline
* No explicit reward model required
* Stable compared with traditional RLHF
* Works naturally with preference datasets
* Can be combined with PEFT/LoRA

---

# 4. Odds Ratio Preference Optimization (ORPO)

**ORPO** is a preference optimization approach that combines supervised learning and preference optimization into a single training objective.

Unlike traditional RLHF pipelines, ORPO does not require a separate reference model or reward model.

### ORPO Concept

```text
Instruction Dataset
        │
        ▼
   Chosen + Rejected
        │
        ▼
   ORPO Objective
        │
        ├── SFT Loss
        │
        └── Preference Loss
        │
        ▼
   Aligned Model
```

### Why ORPO?

ORPO can provide a simpler alignment workflow while simultaneously teaching the model the desired response style and preference behavior.

---

# 5. Reinforcement Learning from Human Feedback (RLHF)

**RLHF** is one of the classical approaches used to align language models with human preferences.

A simplified RLHF pipeline consists of three major stages:

```text
                ┌─────────────────┐
                │   Base Model    │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │       SFT       │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Preference Data │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │  Reward Model   │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │  RL Optimization│
                │      (PPO)      │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │  Aligned LLM   │
                └─────────────────┘
```

### RLHF Components

* Supervised Fine-Tuning
* Human preference data
* Reward modeling
* Policy optimization
* PPO
* KL divergence / reference policy
* Reward maximization

---

# 🔥 SFT vs DPO vs ORPO vs RLHF

| Method | Preference Data | Reward Model | RL Required | Reference Model |
| ------ | --------------: | -----------: | ----------: | --------------: |
| SFT    |               ❌ |            ❌ |           ❌ |               ❌ |
| DPO    |               ✅ |            ❌ |           ❌ |               ✅ |
| ORPO   |               ✅ |            ❌ |           ❌ |               ❌ |
| RLHF   |               ✅ |            ✅ |           ✅ |         Usually |

### Simplified Interpretation

```text
SFT
↓
Teach the model what to say

DPO
↓
Teach the model which response is preferred

ORPO
↓
Combine supervised learning + preference optimization

RLHF
↓
Train a reward model and optimize the LLM using reinforcement learning
```

---

# 🏗️ Repository Structure

```text
LLM-Fine-Tuning-Alignment/
│
├── 📁 data/
│   ├── sft/
│   │   └── instructions.json
│   │
│   ├── preference/
│   │   ├── dpo_dataset.json
│   │   └── orpo_dataset.json
│   │
│   └── rlhf/
│       ├── prompts.json
│       └── preference_data.json
│
├── 📁 notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_sft.ipynb
│   ├── 03_dpo.ipynb
│   ├── 04_orpo.ipynb
│   └── 05_rlhf.ipynb
│
├── 📁 src/
│   ├── data/
│   ├── training/
│   ├── evaluation/
│   └── inference/
│
├── 📁 configs/
│   ├── sft.yaml
│   ├── dpo.yaml
│   ├── orpo.yaml
│   └── rlhf.yaml
│
├── 📁 models/
│   └── .gitkeep
│
├── 📁 outputs/
│   └── .gitkeep
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# 🛠️ Tech Stack

The project is primarily built using the modern Hugging Face and PyTorch ecosystem.

### Core

* Python
* PyTorch
* Hugging Face Transformers
* Hugging Face Datasets
* Hugging Face TRL
* PEFT
* Accelerate

### Fine-Tuning

* LoRA
* QLoRA
* Parameter-Efficient Fine-Tuning
* 4-bit / 8-bit quantization

### Alignment

* SFT
* DPO
* ORPO
* RLHF
* PPO
* Reward Modeling

### Evaluation

* Training loss
* Validation loss
* Preference accuracy
* Response quality
* Human evaluation
* Model comparison

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/LLM-Fine-Tuning-Alignment.git

cd LLM-Fine-Tuning-Alignment
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it.

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 📦 Example Requirements

```text
torch
transformers
datasets
trl
peft
accelerate
bitsandbytes
sentencepiece
scipy
numpy
pandas
```

---

# 🧪 Training

## SFT

Example workflow:

```python
from trl import SFTTrainer

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    processing_class=tokenizer,
)

trainer.train()
```

---

## DPO

```python
from trl import DPOTrainer

trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    train_dataset=preference_dataset,
    processing_class=tokenizer,
)

trainer.train()
```

---

## ORPO

```python
from trl import ORPOTrainer

trainer = ORPOTrainer(
    model=model,
    train_dataset=preference_dataset,
    processing_class=tokenizer,
)

trainer.train()
```

---

# 📊 Evaluation

Models should be evaluated before and after fine-tuning.

### Evaluation Pipeline

```text
Base Model
     │
     ├──────► Evaluation
     │
     ▼
SFT Model
     │
     ├──────► Evaluation
     │
     ▼
DPO Model
     │
     ├──────► Evaluation
     │
     ▼
ORPO Model
     │
     ├──────► Evaluation
     │
     ▼
RLHF Model
```

Possible evaluation dimensions:

| Metric                | Purpose                        |
| --------------------- | ------------------------------ |
| Training Loss         | Measure optimization           |
| Validation Loss       | Detect overfitting             |
| Preference Accuracy   | Measure preference learning    |
| Response Quality      | Evaluate generated responses   |
| Instruction Following | Measure task adherence         |
| Helpfulness           | Evaluate usefulness            |
| Safety                | Evaluate undesirable behavior  |
| Human Evaluation      | Real-world response assessment |

---

# 💻 Inference

After training, the model can be loaded for inference:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("./models/final")
model = AutoModelForCausalLM.from_pretrained("./models/final")

prompt = "Explain what a neural network is."

inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_new_tokens=200
)

response = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print(response)
```

---

# ⚡ Parameter-Efficient Fine-Tuning

For large models, full fine-tuning can require significant GPU memory.

This project therefore explores **LoRA** and **QLoRA**.

### Full Fine-Tuning

```text
Model Parameters
       ↓
All Parameters Updated
       ↓
High GPU Memory
```

### LoRA

```text
Base Model
    │
    ├── Frozen Parameters
    │
    └── Trainable LoRA Adapters
             ↓
        Fine-Tuned Model
```

This significantly reduces the number of trainable parameters.

---

# 📈 Experiments

The repository is designed to compare different alignment approaches under similar conditions.

Example experiment matrix:

| Experiment   | Method     | Trainable Parameters | Loss | Preference Accuracy |
| ------------ | ---------- | -------------------: | ---: | ------------------: |
| Baseline     | Base Model |                    - |    - |                   - |
| Experiment 1 | SFT        |                  TBD |  TBD |                 TBD |
| Experiment 2 | DPO        |                  TBD |  TBD |                 TBD |
| Experiment 3 | ORPO       |                  TBD |  TBD |                 TBD |
| Experiment 4 | RLHF       |                  TBD |  TBD |                 TBD |

Results can be updated as experiments are completed.

---

# 🧠 Key Learnings

This project focuses on understanding the complete lifecycle of adapting an LLM:

```text
Dataset Creation
       ↓
Data Cleaning
       ↓
Prompt Formatting
       ↓
Tokenization
       ↓
SFT
       ↓
Preference Dataset
       ↓
DPO / ORPO / RLHF
       ↓
Evaluation
       ↓
Inference
```

Important concepts explored include:

* Why pretrained models need instruction tuning
* How SFT changes model behavior
* How preference datasets are structured
* How DPO works without a reward model
* How ORPO combines SFT and preference optimization
* How traditional RLHF works
* Reward modeling
* PPO-based optimization
* KL regularization
* LoRA and QLoRA
* Quantization
* GPU memory optimization
* Model evaluation

---

# 🎯 Project Goals

The main objectives of this project are:

* Understand modern LLM fine-tuning techniques
* Implement instruction tuning from scratch
* Explore preference optimization
* Compare SFT, DPO, ORPO, and RLHF
* Experiment with PEFT techniques
* Understand reward modeling
* Evaluate aligned models
* Build reproducible LLM training pipelines

---

# 🔬 Future Improvements

Planned improvements include:

* [ ] Add more instruction datasets
* [ ] Add larger language models
* [ ] Implement QLoRA experiments
* [ ] Add automated evaluation
* [ ] Add benchmark datasets
* [ ] Add reward-model training
* [ ] Implement PPO-based RLHF
* [ ] Compare alignment methods quantitatively
* [ ] Add experiment tracking
* [ ] Add TensorBoard / Weights & Biases integration
* [ ] Build an inference API
* [ ] Add a Gradio demonstration
* [ ] Add model cards for trained checkpoints

---

# 🤝 Contributing

Contributions are welcome.

```bash
git checkout -b feature/new-experiment

git add .

git commit -m "Add new alignment experiment"

git push origin feature/new-experiment
```

Then open a Pull Request.

---

# 📜 License

This project is released under the MIT License.

See `LICENSE` for more information.

---

# 👨‍💻 Author

**Harsh Bhushan Dixit**

This repository is intended as a practical exploration of **LLM fine-tuning, preference optimization, and alignment techniques**.

---

## ⭐ If You Find This Useful

If this repository helps you understand LLM fine-tuning and alignment, consider giving it a ⭐ on GitHub.

```text
SFT → DPO → ORPO → RLHF
 │      │      │      │
 ▼      ▼      ▼      ▼
Instruction   Preference   Reinforcement
 Fine-Tuning  Alignment    Learning
```

**Building better LLMs starts with understanding how they learn. 🚀**
