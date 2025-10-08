# Visual Oddball Classification

This is a simplified version of the Visual Oddball codebase that only includes support for LDA (Linear Discriminant Analysis) classifier.

## Project Structure

```
Project/
├── main.py                  # Main entry point
├── config.py                # Configuration settings
├── constants.py             # Constants for P3 dataset
├── constants_avo.py         # Constants for AVO dataset
├── data_utils.py            # Data utilities
├── data_cache.py            # Data caching system
├── preprocessor.py          # EEG data preprocessing
├── models.py                # LDA model definition
├── utils.py                 # Utility functions
├── experiment.py            # Experiment logic
├── experiment_logger.py     # Logging utilities
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## Requirements

- Python 3.10+
- conda environment (recommended)

## Installation

1. Create and activate conda environment:
```bash
conda create -n eeg python=3.11
conda activate eeg
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Configuration

Edit `config.py` to configure your experiment:

- **Dataset selection**: Choose between P3, AVO, or combined datasets
- **Electrode list**: Select 'common' or 'all' channels
- **Classifier**: Set to 'lda' or other new models
- **Training mode**: Choose between separate subject or pooled training
- **Random seeds**: Configure seeds for reproducibility

## Usage

Run experiments with:

```bash
python main.py
```

## Datasets

### Download Links

- **P3 dataset**: Download the "P3 Raw Data BIDS-Compatible" folder from [OSF](https://osf.io/etdkz/files/osfstorage)
- **AVO dataset** (ds005863): Download from [NEMAR](https://nemar.org/dataexplorer/detail?dataset_id=ds005863)

### Dataset Paths

By default, the code expects datasets at:
- P3 dataset: `../P3_Raw_Data_BIDS-Compatible`
- AVO dataset: `../ds005863`

Update `P3_DATA_DIR` and `AVO_DATA_DIR` in `config.py` to match your dataset locations.

## Output

- Results are logged to the `./log` directory
- Cached preprocessed data is stored in `./cache` directory (if caching is enabled)

## Features

- **LDA classifier** for binary classification (oddball vs standard events)
- **Data caching** for faster repeated runs
- **Multi-seed training** for robust results
- **Detailed metrics**: Accuracy, Precision, Recall, F1-Score, AUC
- **Flexible configuration** for different experimental setups

## Notes

- This simplified version only supports LDA classifier
- The code automatically balances datasets by sampling standard events to match oddball events

