#!/bin/bash
# =============================================================================
# NewsSumm-Plus Training Scripts
# Multi-Document News Summarization
# =============================================================================

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Default paths
TRAIN_FILE="data/raw/newssumm/train.json"
VAL_FILE="data/raw/newssumm/validation.json"
TEST_FILE="data/raw/newssumm/test.json"

# =============================================================================
# PREPROCESSING
# =============================================================================
preprocess() {
    echo -e "${GREEN}Running preprocessing...${NC}"
    python scripts/preprocess_newssumm.py "$1"
    echo -e "${GREEN}Preprocessing complete!${NC}"
}

# =============================================================================
# 2.1 LONG-CONTEXT ENCODER-DECODER MODELS
# =============================================================================

# LED Base (16K context)
train_led_base() {
    echo -e "${GREEN}Training LED Base...${NC}"
    python train_long_context.py \
        --model_name allenai/led-base-16384 \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/led-base \
        --max_input_length 8192 \
        --max_target_length 256 \
        --batch_size 1 \
        --gradient_accumulation_steps 8 \
        --learning_rate 3e-5 \
        --num_epochs 5 \
        --gradient_checkpointing \
        --fp16 \
        "$@"
}

# PRIMERA (Multi-document pretrained)
train_primera() {
    echo -e "${GREEN}Training PRIMERA...${NC}"
    python train_long_context.py \
        --model_name allenai/PRIMERA \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/primera \
        --max_input_length 4096 \
        --max_target_length 256 \
        --batch_size 1 \
        --gradient_accumulation_steps 8 \
        --learning_rate 3e-5 \
        --num_epochs 5 \
        --gradient_checkpointing \
        --fp16 \
        "$@"
}

# LongT5 Base (TGlobal attention)
train_longt5() {
    echo -e "${GREEN}Training LongT5...${NC}"
    python train_long_context.py \
        --model_name google/long-t5-tglobal-base \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/longt5-base \
        --max_input_length 8192 \
        --max_target_length 256 \
        --batch_size 1 \
        --gradient_accumulation_steps 8 \
        --learning_rate 3e-5 \
        --num_epochs 5 \
        --gradient_checkpointing \
        --fp16 \
        "$@"
}

# =============================================================================
# 2.2 INSTRUCTION/LLM-STYLE MODELS (Encoder-Decoder)
# =============================================================================

# Flan-T5 Base (with instruction mode)
train_flan_t5_base() {
    echo -e "${GREEN}Training Flan-T5 Base...${NC}"
    python train_long_context.py \
        --model_name google/flan-t5-base \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/flan-t5-base \
        --max_input_length 512 \
        --max_target_length 128 \
        --batch_size 4 \
        --gradient_accumulation_steps 4 \
        --learning_rate 5e-5 \
        --num_epochs 5 \
        --instruction_mode \
        --prompt_style default \
        --fp16 \
        "$@"
}

# Flan-T5 Large
train_flan_t5_large() {
    echo -e "${GREEN}Training Flan-T5 Large...${NC}"
    python train_long_context.py \
        --model_name google/flan-t5-large \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/flan-t5-large \
        --max_input_length 512 \
        --max_target_length 128 \
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --learning_rate 5e-5 \
        --num_epochs 5 \
        --instruction_mode \
        --prompt_style default \
        --gradient_checkpointing \
        --fp16 \
        "$@"
}

# Flan-T5 XL
train_flan_t5_xl() {
    echo -e "${GREEN}Training Flan-T5 XL...${NC}"
    python train_long_context.py \
        --model_name google/flan-t5-xl \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/flan-t5-xl \
        --max_input_length 512 \
        --max_target_length 128 \
        --batch_size 1 \
        --gradient_accumulation_steps 16 \
        --learning_rate 3e-5 \
        --num_epochs 3 \
        --instruction_mode \
        --prompt_style default \
        --gradient_checkpointing \
        --fp16 \
        "$@"
}

# =============================================================================
# 2.2 DECODER-ONLY LLMs (with LoRA)
# =============================================================================

# Mistral 7B with LoRA
train_mistral_lora() {
    echo -e "${GREEN}Training Mistral 7B with LoRA...${NC}"
    python train_llm_lora.py \
        --base_model mistralai/Mistral-7B-v0.1 \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/mistral-7b-lora \
        --quantization 4bit \
        --lora_rank 16 \
        --lora_alpha 32 \
        --max_length 2048 \
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --learning_rate 2e-4 \
        --num_epochs 3 \
        --prompt_style concise \
        --chat_template mistral \
        "$@"
}

# LLaMA-2 7B with LoRA
train_llama2_lora() {
    echo -e "${GREEN}Training LLaMA-2 7B with LoRA...${NC}"
    python train_llm_lora.py \
        --base_model meta-llama/Llama-2-7b-hf \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/llama2-7b-lora \
        --quantization 4bit \
        --lora_rank 16 \
        --lora_alpha 32 \
        --max_length 2048 \
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --learning_rate 2e-4 \
        --num_epochs 3 \
        --chat_template llama \
        "$@"
}

# Qwen2 7B with LoRA
train_qwen2_lora() {
    echo -e "${GREEN}Training Qwen2 7B with LoRA...${NC}"
    python train_llm_lora.py \
        --base_model Qwen/Qwen2-7B \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/qwen2-7b-lora \
        --quantization 4bit \
        --lora_rank 16 \
        --lora_alpha 32 \
        --max_length 2048 \
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --learning_rate 2e-4 \
        --num_epochs 3 \
        --chat_template chatml \
        "$@"
}

# Gemma 7B with LoRA
train_gemma_lora() {
    echo -e "${GREEN}Training Gemma 7B with LoRA...${NC}"
    python train_llm_lora.py \
        --base_model google/gemma-7b \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/gemma-7b-lora \
        --quantization 4bit \
        --lora_rank 16 \
        --lora_alpha 32 \
        --max_length 2048 \
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --learning_rate 2e-4 \
        --num_epochs 3 \
        --chat_template plain \
        "$@"
}

# =============================================================================
# QUICK TEST COMMANDS (10 samples)
# =============================================================================

test_led() {
    echo -e "${YELLOW}Quick test: LED Base (10 samples)${NC}"
    python train_long_context.py \
        --model_name allenai/led-base-16384 \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/test-led \
        --max_input_length 4096 \
        --max_target_length 256 \
        --batch_size 1 \
        --num_epochs 2 \
        --max_train_samples 10 \
        --max_val_samples 5
}

test_flan_t5() {
    echo -e "${YELLOW}Quick test: Flan-T5 Base (10 samples)${NC}"
    python train_long_context.py \
        --model_name google/flan-t5-base \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/test-flan-t5 \
        --max_input_length 512 \
        --max_target_length 128 \
        --batch_size 2 \
        --num_epochs 2 \
        --instruction_mode \
        --max_train_samples 10 \
        --max_val_samples 5
}

test_mistral_lora() {
    echo -e "${YELLOW}Quick test: Mistral LoRA (10 samples)${NC}"
    python train_llm_lora.py \
        --base_model mistralai/Mistral-7B-v0.1 \
        --train_file $TRAIN_FILE \
        --val_file $VAL_FILE \
        --output_dir results/test-mistral-lora \
        --quantization 4bit \
        --max_length 1024 \
        --batch_size 1 \
        --num_epochs 1 \
        --max_train_samples 10 \
        --max_val_samples 5 \
        --rouge_eval_samples 5
}

# =============================================================================
# TRAIN ALL MODELS
# =============================================================================

train_all_baselines() {
    echo -e "${GREEN}Training all baseline models...${NC}"
    train_led_base
    train_primera
    train_longt5
    train_flan_t5_base
    train_flan_t5_large
}

train_all_llms() {
    echo -e "${GREEN}Training all LLM models with LoRA...${NC}"
    train_mistral_lora
    train_llama2_lora
    train_qwen2_lora
    train_gemma_lora
}

train_all() {
    train_all_baselines
    train_all_llms
}

# =============================================================================
# HELP
# =============================================================================

show_help() {
    echo "NewsSumm-Plus Training Scripts"
    echo ""
    echo "Usage: ./run.sh <command> [options]"
    echo ""
    echo "Commands:"
    echo "  preprocess <file>      Preprocess raw data file"
    echo ""
    echo "  === Long-Context Models (2.1) ==="
    echo "  train_led_base         Train LED Base (16K context)"
    echo "  train_primera          Train PRIMERA (multi-doc pretrained)"
    echo "  train_longt5           Train LongT5 (TGlobal attention)"
    echo ""
    echo "  === Instruction Models (2.2 Encoder-Decoder) ==="
    echo "  train_flan_t5_base     Train Flan-T5 Base"
    echo "  train_flan_t5_large    Train Flan-T5 Large"
    echo "  train_flan_t5_xl       Train Flan-T5 XL"
    echo ""
    echo "  === LLM LoRA Models (2.2 Decoder-Only) ==="
    echo "  train_mistral_lora     Train Mistral 7B with LoRA"
    echo "  train_llama2_lora      Train LLaMA-2 7B with LoRA"
    echo "  train_qwen2_lora       Train Qwen2 7B with LoRA"
    echo "  train_gemma_lora       Train Gemma 7B with LoRA"
    echo ""
    echo "  === Quick Tests ==="
    echo "  test_led               Quick test LED (10 samples)"
    echo "  test_flan_t5           Quick test Flan-T5 (10 samples)"
    echo "  test_mistral_lora      Quick test Mistral LoRA (10 samples)"
    echo ""
    echo "  === Batch Training ==="
    echo "  train_all_baselines    Train all encoder-decoder models"
    echo "  train_all_llms         Train all LLM models"
    echo "  train_all              Train everything"
    echo ""
    echo "Examples:"
    echo "  ./run.sh train_led_base"
    echo "  ./run.sh train_mistral_lora --max_train_samples 100"
    echo "  ./run.sh test_flan_t5"
}

# =============================================================================
# MAIN
# =============================================================================

if [ $# -eq 0 ]; then
    show_help
    exit 0
fi

case "$1" in
    preprocess)
        shift
        preprocess "$@"
        ;;
    train_led_base)
        shift
        train_led_base "$@"
        ;;
    train_primera)
        shift
        train_primera "$@"
        ;;
    train_longt5)
        shift
        train_longt5 "$@"
        ;;
    train_flan_t5_base)
        shift
        train_flan_t5_base "$@"
        ;;
    train_flan_t5_large)
        shift
        train_flan_t5_large "$@"
        ;;
    train_flan_t5_xl)
        shift
        train_flan_t5_xl "$@"
        ;;
    train_mistral_lora)
        shift
        train_mistral_lora "$@"
        ;;
    train_llama2_lora)
        shift
        train_llama2_lora "$@"
        ;;
    train_qwen2_lora)
        shift
        train_qwen2_lora "$@"
        ;;
    train_gemma_lora)
        shift
        train_gemma_lora "$@"
        ;;
    test_led)
        shift
        test_led "$@"
        ;;
    test_flan_t5)
        shift
        test_flan_t5 "$@"
        ;;
    test_mistral_lora)
        shift
        test_mistral_lora "$@"
        ;;
    train_all_baselines)
        shift
        train_all_baselines "$@"
        ;;
    train_all_llms)
        shift
        train_all_llms "$@"
        ;;
    train_all)
        shift
        train_all "$@"
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        echo -e "${RED}Unknown command: $1${NC}"
        show_help
        exit 1
        ;;
esac