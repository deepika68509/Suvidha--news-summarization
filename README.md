# NewsSumm-Plus

Multi-Document News Summarization Research Project

## Project Structure

```
newssumm-plus/
│
├── data/
│   ├── raw/newssumm/          # JSON split files
│   ├── processed/              # Pickle files for fast loading
│   └── stats/                  # Statistics and plots
│
├── datasets/
│   └── newssumm_dataset.py     # PyTorch Dataset loader
│
├── models/
│   ├── baselines/              # Baseline models (PRIMERA, LED, etc.)
│   ├── llms/                   # LLM fine-tuning with LoRA
│   └── novel/                  # Novel model architectures
│
├── scripts/
│   ├── preprocess_newssumm.py  # Data preprocessing pipeline
│   └── text_cleaner.py         # Text cleaning utilities
│
├── configs/                    # Model configuration files
├── results/                    # Generated summaries and scores
├── docs/                       # Documentation
│
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Data

Place your NewsSumm Excel file in the project root directory. The file should contain:
- A cluster/story ID column (e.g., `cluster_id`, `story_id`)
- An article text column (e.g., `text`, `article`, `content`)
- A summary column (e.g., `summary`, `reference_summary`)
- Optional: title, source, date, author columns

### 3. Run Preprocessing

```bash
python scripts/preprocess_newssumm.py path/to/your/excel_file.xlsx
```

This will:
1. Load and analyze the Excel file
2. Group articles by cluster ID
3. Create train/validation/test splits (80/10/10)
4. Extract metadata
5. Clean text (HTML removal, unicode normalization)
6. Generate statistics and plots

### 4. Output Files

After preprocessing, you'll find:

**JSON Files** (`data/raw/newssumm/`):
- `train.json` - Training clusters
- `validation.json` - Validation clusters
- `test.json` - Test clusters
- `metadata.json` - Split information

**Pickle Files** (`data/processed/`):
- Fast-loading versions of the splits

**Statistics** (`data/stats/`):
- `token_distribution.png` - Tokens per document histogram
- `docs_per_cluster.png` - Documents per cluster histogram
- `dataset_statistics.json` - Aggregate statistics

## Data Format

Each entry in the JSON files follows this schema:

```json
{
  "cluster_id": "unique_cluster_identifier",
  "documents": ["document 1 text", "document 2 text", "..."],
  "titles": ["title 1", "title 2", "..."],
  "metadata": {
    "source": ["source1", "source2"],
    "date": ["date1", "date2"],
    "author": ["author1", "author2"]
  },
  "reference_summary": "human written summary text"
}
```

## Using the Dataset Loader

```python
from datasets.newssumm_dataset import NewsSummDataset, create_dataloader
from transformers import AutoTokenizer

# Load dataset
dataset = NewsSummDataset('data/raw/newssumm/train.json')

# With tokenizer for transformer models
tokenizer = AutoTokenizer.from_pretrained('facebook/bart-base')
dataset = NewsSummDataset(
    'data/raw/newssumm/train.json',
    tokenizer=tokenizer,
    max_input_length=1024,
    max_output_length=256
)

# Create DataLoader for training
dataloader = create_dataloader(
    dataset,
    tokenizer=tokenizer,
    batch_size=8,
    max_input_length=1024,
    max_output_length=256
)
```

## Text Cleaning

The preprocessing pipeline includes:

- ✅ HTML tag removal
- ✅ HTML entity decoding
- ✅ Unicode normalization (NFC)
- ✅ Whitespace normalization
- ✅ Special character handling

**Not performed** (to preserve information):
- ❌ Aggressive truncation
- ❌ Named entity removal
- ❌ Lowercasing (optional)

## Configuration

Random seed for reproducibility: `42`

Split ratios:
- Train: 80%
- Validation: 10%
- Test: 10%

## Phase 1 Checklist

- [x] Step 1: Load Excel file with auto-detection
- [x] Step 2: Group articles by cluster ID
- [x] Step 3: Create train/val/test splits
- [x] Step 4: Metadata extraction
- [x] Step 5: Text cleaning utilities
- [x] Step 6: Tokenization statistics
- [x] Step 7: Dataset loader module

## License

Research use only.
