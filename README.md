# AI/ML Interview Assistant — Fine-Tuning, Distillation & LLMOps

An end-to-end project that fine-tunes a small Llama-based language model to answer **AI/ML technical interview questions** in a structured format.

The project demonstrates the complete pipeline:

```text
Training Data
     ↓
QLoRA Fine-Tuning
     ↓
Fine-Tuned Teacher
     ↓
Knowledge Distillation
     ↓
Student Model
     ↓
FastAPI Serving
     ↓
Evaluation Gate
     ↓
Docker
```

The assistant generates answers in the following format:

```text
Short Answer
↓
Detailed Explanation
↓
Example
↓
Interview Tip
```

## Project Structure

```text
fine_tuning_distillation_llmops/
├── data/
│   ├── sample_train.jsonl
│   └── eval_prompts.jsonl
│
├── fine_tuning/
│   ├── config.py
│   ├── train_lora.py
│   ├── inference_compare.py
│   └── README.md
│
├── distillation/
│   ├── distill.py
│   ├── evaluate_student.py
│   └── README.md
│
├── llmops/
│   ├── app.py
│   ├── eval.py
│   ├── Dockerfile
│   ├── requirements.txt
│   └── README.md
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Model

**Base Model**

```text
unsloth/Llama-3.2-1B-Instruct-bnb-4bit
```

**Fine-Tuning Method**

```text
QLoRA + Unsloth
```

**Training Dataset**

~2,400 custom AI/ML interview examples in JSONL chat format.

**Evaluation Dataset**

50 unseen AI/ML interview questions.

## Setup

### Clone

```bash
git clone <your-repository-url>
cd fine_tuning_distillation_llmops
```

### Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r llmops/requirements.txt
```

### Verify GPU

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT DETECTED')"
```

## Run the Pipeline

### 1. Fine-Tuning

```bash
cd fine_tuning
python train_lora.py
```

LoRA adapter:

```text
fine_tuning/outputs/lora-adapter
```

Evaluate base vs fine-tuned model:

```bash
python inference_compare.py
```

Result:

```text
Base ROUGE-L       : 0.149
Fine-Tuned ROUGE-L : 0.248
```

### 2. Distillation

```bash
cd ../distillation
python distill.py
```

Student model:

```text
distillation/outputs/student-model
```

Evaluate teacher vs student:

```bash
python evaluate_student.py
```

Result:

```text
Teacher ROUGE-L : 0.242
Student ROUGE-L : 0.240
Quality Gap     : 0.003
Speedup         : 1.3×
Parameter Drop  : 1.3%
```

### 3. LLMOps

```bash
cd ../llmops
```

Start FastAPI:

```bash
python -m uvicorn app:app --reload --port 8000
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

Health check:

```text
GET /health
```

Generate answer:

```text
POST /generate
```

Example:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d "{\"prompt\":\"What is overfitting?\"}"
```

### 4. Automated Evaluation

Keep the API running and open another terminal:

```bash
cd llmops
python eval.py
```

Result:

```text
Average ROUGE-L : 0.242
Average latency : 2.948s
Threshold       : 0.20
Max latency     : 15.0s
EVAL GATE       : PASS
```

## Docker

Build from the repository root:

```bash
docker build -f llmops/Dockerfile -t ai-ml-interview-assistant .
```

Run:

```bash
docker run -p 8000:8000 ai-ml-interview-assistant
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Final Results

| Metric | Result |
|---|---:|
| Base ROUGE-L | 0.149 |
| Fine-Tuned ROUGE-L | 0.248 |
| Evaluation ROUGE-L | 0.242 |
| Average Latency | 2.948s |
| Evaluation Gate | **PASS** |
| Teacher ROUGE-L | 0.242 |
| Student ROUGE-L | 0.240 |
| Quality Gap | 0.003 |
| Student Speedup | 1.3× |
| Parameter Reduction | 1.3% |

## Troubleshooting

| Problem | Fix |
|---|---|
| CUDA not detected | Verify NVIDIA driver and CUDA-enabled PyTorch |
| CUDA out of memory | Reduce sequence length/batch size or use a smaller model |
| Unsloth installation error | Use the CUDA-specific Unsloth installation instructions |
| bitsandbytes error | Use Linux/WSL2 with NVIDIA CUDA support |
| Docker build is slow | First build installs large ML dependencies; later builds use Docker cache |
| API model not found | Run fine-tuning first and ensure `fine_tuning/outputs/lora-adapter` exists |
