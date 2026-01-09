# Phase 2: Model Training Documentation

> Multi-Document News Summarization — Training Report

---

## 📋 Overview

| Item | Details |
|------|---------|
| **Dataset** | NewsSumm (Indian news articles) |
| **Training Samples** | 4,392 clusters |
| **Validation Samples** | 549 clusters |
| **Test Samples** | 549 clusters |
| **Avg. Documents/Cluster** | ~63 |

---

## 🖥️ Hardware Configuration

| Component | Specification |
|-----------|---------------|
| **OS** | Windows 11 |
| **Python** | 3.13.7 |
| **PyTorch** | 2.9.1 |
| **CUDA** | Check with `torch.cuda.is_available()` |

> **Note:** Initial tests were run on CPU. For full training, GPU with ≥16GB VRAM recommended.

---

## 🧪 Models Tested

### 1. LED (Longformer Encoder-Decoder)

| Parameter | Value |
|-----------|-------|
| **Model** | `allenai/led-base-16384` |
| **Max Input Length** | 16,384 tokens |
| **Attention Window** | 512 tokens (local) |
| **Global Attention** | First token |
| **Parameters** | ~162M |

**Test Run (10 samples):**
```
Train Loss: 2.56
Eval Loss: 2.32
ROUGE-1: 44.39 | ROUGE-2: 24.06 | ROUGE-L: 37.13
```

**Command:**
```bash
python train_long_context.py \
    --model_name allenai/led-base-16384 \
    --train_file data/raw/newssumm/train.json \
    --val_file data/raw/newssumm/validation.json \
    --output_dir results/led-base-test \
    --max_input_length 4096 \
    --max_target_length 256 \
    --batch_size 1 \
    --num_epochs 2 \
    --max_train_samples 10 \
    --max_val_samples 5
```

---

### 2. Flan-T5 (Instruction-Tuned)

| Parameter | Value |
|-----------|-------|
| **Model** | `google/flan-t5-base` |
| **Max Input Length** | 512 tokens (default) |
| **Instruction Mode** | Enabled |
| **Parameters** | ~248M |

**Test Run (10 samples):**
```
Train Loss: 2.22
Eval Loss: 1.91
ROUGE-1: 32.36 | ROUGE-2: 17.15 | ROUGE-L: 25.89
```

**Command:**
```bash
python train_long_context.py \
    --model_name google/flan-t5-base \
    --train_file data/raw/newssumm/train.json \
    --val_file data/raw/newssumm/validation.json \
    --output_dir results/flan-t5-base-test \
    --max_input_length 512 \
    --max_target_length 128 \
    --batch_size 2 \
    --num_epochs 2 \
    --instruction_mode \
    --prompt_style default \
    --max_train_samples 10 \
    --max_val_samples 5
```

---

### 3. LLM with LoRA (Prepared, Not Yet Trained)

| Parameter | Value |
|-----------|-------|
| **Target Models** | Mistral-7B, LLaMA-2-7B, Gemma-7B, Qwen2-7B |
| **Quantization** | 4-bit (NF4) |
| **LoRA Rank** | 16 (default) |
| **LoRA Alpha** | 32 (default) |
| **Min VRAM** | 16GB (4-bit), 24GB (8-bit) |

**Example Command:**
```bash
python train_llm_lora.py \
    --base_model mistralai/Mistral-7B-v0.1 \
    --train_file data/raw/newssumm/train.json \
    --val_file data/raw/newssumm/validation.json \
    --output_dir results/mistral-lora \
    --quantization 4bit \
    --lora_rank 16 \
    --lora_alpha 32 \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --num_epochs 3
```

---

## ⏱️ Training Time Estimates

| Model | Batch Size | Samples | Time/Epoch | Hardware |
|-------|------------|---------|------------|----------|
| LED-base | 1 | 10 | ~2 min | CPU |
| Flan-T5-base | 2 | 10 | ~1 min | CPU |
| LED-base | 1 | 4,392 | ~4-6 hrs | GPU (T4) |
| Mistral-7B (LoRA) | 2 | 4,392 | ~8-12 hrs | GPU (A100) |

> Times are estimates. Actual times depend on hardware and sequence length.

---

## 🔧 Max Input Length by Model

| Model | Max Tokens | Recommended | Notes |
|-------|------------|-------------|-------|
| `led-base-16384` | 16,384 | 4,096–8,192 | Use gradient checkpointing |
| `primera` | 4,096 | 4,096 | Multi-doc pretrained |
| `flan-t5-base` | 512 | 512 | Truncates long inputs |
| `flan-t5-large` | 512 | 512 | Use with instruction mode |
| `longt5-base` | 16,384 | 4,096–8,192 | TGlobal attention |
| `mistral-7b` | 8,192 | 2,048–4,096 | With LoRA + 4-bit |
| `llama-2-7b` | 4,096 | 2,048 | With LoRA + 4-bit |

---

## ⚠️ OOM Issues & Solutions

### Issue 1: CUDA Out of Memory with LED

**Symptom:**
```
RuntimeError: CUDA out of memory. Tried to allocate X GiB
```

**Solutions:**
1. Reduce `--max_input_length` (try 4096 → 2048)
2. Reduce `--batch_size` to 1
3. Enable gradient checkpointing: `--gradient_checkpointing`
4. Use `--fp16` for mixed precision

### Issue 2: OOM with LLMs (7B+ parameters)

**Solutions:**
1. Use 4-bit quantization: `--quantization 4bit`
2. Increase gradient accumulation: `--gradient_accumulation_steps 16`
3. Reduce sequence length: `--max_length 1024`
4. Enable gradient checkpointing (default in LoRA script)

### Issue 3: Slow Training on CPU

**Symptom:** Training takes hours for small batches.

**Solutions:**
1. Use Google Colab (free T4 GPU)
2. Use Kaggle Notebooks (free P100 GPU)
3. Reduce `--max_train_samples` for testing

### Issue 4: Dataset Returns Non-Tensor Fields

**Symptom:**
```
ValueError: expected Tensor as element 0 in argument 0, but got str
```

**Solution:** Fixed in `long_context_dataset.py` — removed `cluster_id` and `num_documents` from `__getitem__` return.

### Issue 5: Negative Token IDs in Predictions

**Symptom:**
```
OverflowError: out of range integral type conversion attempted
```

**Solution:** Fixed in `RougeComputeMetrics` — added `np.where(predictions >= 0, predictions, tokenizer.pad_token_id)`.

---

## 📁 Output Structure

After training, results are saved as:

```
results/
├── led-base-test/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── train_results.json
│   ├── eval_results.json
│   ├── all_results.json
│   └── logs/
│       └── events.out.tfevents.*
│
├── flan-t5-base-test/
│   └── (same structure)
│
└── mistral-lora/
    ├── lora_adapter/
    │   ├── adapter_config.json
    │   ├── adapter_model.safetensors
    │   └── tokenizer.json
    ├── training_config.json
    ├── rouge_history.json
    └── logs/
```

---

## 🚀 Recommended Training Configurations

### For Quick Testing (CPU/Low VRAM)
```bash
python train_long_context.py \
    --model_name google/flan-t5-base \
    --max_input_length 256 \
    --batch_size 2 \
    --max_train_samples 50 \
    --num_epochs 1
```

### For Full Training (GPU ≥16GB)
```bash
python train_long_context.py \
    --model_name allenai/led-base-16384 \
    --max_input_length 8192 \
    --max_target_length 256 \
    --batch_size 2 \
    --gradient_accumulation_steps 4 \
    --num_epochs 5 \
    --gradient_checkpointing \
    --fp16
```

### For LLM LoRA Training (GPU ≥24GB)
```bash
python train_llm_lora.py \
    --base_model mistralai/Mistral-7B-v0.1 \
    --quantization 4bit \
    --lora_rank 32 \
    --lora_alpha 64 \
    --batch_size 1 \
    --gradient_accumulation_steps 16 \
    --num_epochs 3 \
    --max_length 2048
```

---

## 📊 Evaluation Metrics

All models are evaluated using:

| Metric | Description |
|--------|-------------|
| **ROUGE-1** | Unigram overlap |
| **ROUGE-2** | Bigram overlap |
| **ROUGE-L** | Longest common subsequence |

Evaluation is performed after each epoch on the validation set.

---

## 📝 Scripts Reference

| Script | Purpose |
|--------|---------|
| `train_long_context.py` | Train LED, PRIMERA, T5, Flan-T5 |
| `train_llm_lora.py` | LoRA fine-tuning for LLaMA, Mistral, etc. |
| `src/llm_dataset.py` | Dataset for decoder-only LLMs |
| `src/long_context_dataset.py` | Dataset for encoder-decoder models |
| `src/evaluation.py` | ROUGE computation utilities |
| `src/multidoc_formatter.py` | Multi-document formatting |

---

## ✅ Checklist for Full Training

- [ ] GPU with ≥16GB VRAM available
- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] Data preprocessed (`data/raw/newssumm/*.json` exists)
- [ ] Test with small sample first (`--max_train_samples 10`)
- [ ] Monitor GPU memory with `nvidia-smi`
- [ ] Enable gradient checkpointing for long sequences
- [ ] Use TensorBoard to monitor training: `tensorboard --logdir results/*/logs`

---

*Last updated: January 9, 2026*
