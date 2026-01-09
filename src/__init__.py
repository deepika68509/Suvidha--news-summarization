# Source Package
from .multidoc_formatter import (
    build_multidoc_input,
    MultiDocFormatter,
    build_instruction_prompt,
    build_instruction_prompt_with_info,
    get_instruction_prompt,
    SUMMARIZATION_PROMPTS,
)
from .evaluation import compute_rouge, compute_rouge_detailed, compute_all_metrics
from .long_context_dataset import (
    NewsSummLongContextDataset,
    NewsSummLongContextCollator,
    load_newssumm_long_context,
    create_long_context_dataloader,
    PRIMERADataset,
    LEDDataset,
    LLMSummarizationDataset,
)
from .llm_dataset import (
    NewsSummLLMDataset,
    LLMDataCollator,
    create_llm_dataloader,
    prepare_sft_dataset,
    save_sft_dataset,
    CHAT_TEMPLATES,
)

__all__ = [
    # Multi-doc formatter
    'build_multidoc_input',
    'MultiDocFormatter',
    'build_instruction_prompt',
    'build_instruction_prompt_with_info',
    'get_instruction_prompt',
    'SUMMARIZATION_PROMPTS',
    # Evaluation
    'compute_rouge',
    'compute_rouge_detailed',
    'compute_all_metrics',
    # Long-context dataset (encoder-decoder)
    'NewsSummLongContextDataset',
    'NewsSummLongContextCollator',
    'load_newssumm_long_context',
    'create_long_context_dataloader',
    'PRIMERADataset',
    'LEDDataset',
    'LLMSummarizationDataset',
    # LLM dataset (decoder-only)
    'NewsSummLLMDataset',
    'LLMDataCollator',
    'create_llm_dataloader',
    'prepare_sft_dataset',
    'save_sft_dataset',
    'CHAT_TEMPLATES',
]
