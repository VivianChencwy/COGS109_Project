"""
Utility functions for EEG experiments (LDA version)
"""

import os
import numpy as np
import torch
from mne.io import read_raw_eeglab, read_raw_brainvision
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from scipy import stats

from models import create_model, train_model, evaluate
from config import BATCH_SIZE, TRAIN_SIZE, VAL_SIZE, TEST_SIZE, MAX_EPOCHS, seeds
from experiment_logger import log_error
def load_raw(file_path, dataset_type):
    """Load raw EEG data based on dataset type.
    
    Parameters
    ----------
    file_path : str
        Path to the EEG file
    dataset_type : str
        Type of dataset ('P3' or 'AVO')
        
    Returns
    -------
    mne.io.Raw
        Raw EEG data object
    """
    if dataset_type == 'P3': 
        return read_raw_eeglab(file_path, preload=True)
    else: 
        return read_raw_brainvision(file_path, preload=True)




def calculate_statistics(accuracies):
    values = np.array(list(accuracies.values()))
    mean = np.mean(values)
    ci = stats.t.interval(0.95, len(values)-1, loc=mean, scale=stats.sem(values))
    best_subject = max(accuracies.items(), key=lambda x: x[1])
    worst_subject = min(accuracies.items(), key=lambda x: x[1])
    
    return {
        'mean': mean,
        'ci_lower': ci[0],
        'ci_upper': ci[1],
        'best_subject': best_subject,
        'worst_subject': worst_subject
    }
def print_statistics(stats, dataset_name, logger=None, prediction_details=None):
    """
    Print and optionally log statistics in a formatted way.
    """
    out_lines = [
        f"\n{dataset_name} Statistics:",
        f"Mean Accuracy: {stats['mean']:.3f}",
        f"95% Confidence Interval: [{stats['ci_lower']:.3f}, {stats['ci_upper']:.3f}]",
        f"Best Subject: {stats['best_subject'][0]} ({stats['best_subject'][1]:.3f})",
        f"Worst Subject: {stats['worst_subject'][0]} ({stats['worst_subject'][1]:.3f})",
    ]
    
    # Calculate overall metrics if prediction details are provided
    if prediction_details:
        # Calculate mean confusion matrix metrics
        avg_tp = np.mean([details.get('tp', 0) for details in prediction_details.values()])
        avg_tn = np.mean([details.get('tn', 0) for details in prediction_details.values()])
        avg_fp = np.mean([details.get('fp', 0) for details in prediction_details.values()])
        avg_fn = np.mean([details.get('fn', 0) for details in prediction_details.values()])
        
        # Calculate precision, recall, f1 from confusion matrix metrics
        total_precision = avg_tp / (avg_tp + avg_fp) if (avg_tp + avg_fp) > 0 else 0
        total_recall = avg_tp / (avg_tp + avg_fn) if (avg_tp + avg_fn) > 0 else 0
        total_f1 = 2 * (total_precision * total_recall) / (total_precision + total_recall) if (total_precision + total_recall) > 0 else 0
        
        # Calculate AUC (using provided values)
        auc_values = [details.get('auc', 0.5) for details in prediction_details.values()]
        valid_auc_values = [auc for auc in auc_values if not np.isnan(auc)]
        total_auc = np.mean(valid_auc_values) if valid_auc_values else 0.5
        
        out_lines.extend([
            f"Mean Precision: {total_precision:.3f}",
            f"Mean Recall: {total_recall:.3f}",
            f"Mean F1-Score: {total_f1:.3f}",
            f"Mean AUC: {total_auc:.3f}",
            f"Mean Confusion Matrix:",
            f"  TP: {int(round(avg_tp))}, TN: {int(round(avg_tn))}",
            f"  FP: {int(round(avg_fp))}, FN: {int(round(avg_fn))}"
        ])
    
    for line in out_lines:
        print(line)
        if logger is not None:
            logger.info(line)


def run_experiment_with_seed(train_loader, val_loader, test_loader, n_channels, device, 
                           seed, classifier_type, print_model_summary=False, return_details=False):
    np.random.seed(seed)
    model = create_model(n_channels, is_lda=True)
    train_model(model, train_loader, val_loader, test_loader, device, is_lda=True, max_epochs=MAX_EPOCHS)
    
    if return_details:
        test_result = evaluate(model, test_loader, device, is_lda=True, return_details=True)
        return test_result, model
    else:
        accuracy = evaluate(model, test_loader, device, is_lda=True)
        return accuracy, model
def create_data_loaders(data, labels, batch_size=BATCH_SIZE, 
                       train_size=TRAIN_SIZE, val_size=VAL_SIZE, test_size=TEST_SIZE,
                       return_indices=False):
    """Create train, validation, and test data loaders.
    
    Parameters
    ----------
    data : array-like
        Input data
    labels : array-like
        Target labels  
    batch_size : int, default BATCH_SIZE
        Batch size for data loaders
    train_size : float, default TRAIN_SIZE
        Proportion of data for training
    val_size : float, default VAL_SIZE
        Proportion of data for validation
    test_size : float, default TEST_SIZE
        Proportion of data for testing
    return_indices : bool, default False
        If True, also return the indices for each split
        
    Returns
    -------
    tuple
        (train_loader, val_loader, test_loader) or
        (train_loader, val_loader, test_loader, train_indices, val_indices, test_indices)
    """
    temp_size = val_size + test_size
    indices = np.arange(len(data))
    
    train_indices, temp_indices, X_train, X_temp, y_train, y_temp = train_test_split(
        indices, data, labels, test_size=temp_size, stratify=labels
    )
    
    test_ratio = test_size / temp_size  
    val_indices, test_indices, X_val, X_test, y_val, y_test = train_test_split(
        temp_indices, X_temp, y_temp, test_size=test_ratio, stratify=y_temp
    )
    
    # Since dataset is now balanced at source, no need for weighted sampling
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)), 
        batch_size=batch_size, 
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)), 
        batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test)), 
        batch_size=batch_size, shuffle=False
    )
    
    if return_indices:
        return train_loader, val_loader, test_loader, train_indices, val_indices, test_indices
    else:
        return train_loader, val_loader, test_loader
def get_channel_list(electrode_list, dataset_type):
    """Get the appropriate channel list based on configuration.
    
    Parameters
    ----------
    electrode_list : str
        Type of electrode list ('common' or 'all')
    dataset_type : str
        Type of dataset ('P3' or 'AVO')
        
    Returns
    -------
    list
        List of channel names
    """
    from constants import COMMON_CHANNELS, P3_CHANNELS, AVO_CHANNELS
    
    if electrode_list == 'common':
        return COMMON_CHANNELS
    else:
        if dataset_type == 'P3':
            return P3_CHANNELS
        else:
            return AVO_CHANNELS
def process_subject_data(subject_id_or_dir, dataset_dir_or_obj, preprocessor, logger, dataset_type='P3'):
    """Process a single subject's data for either P3 or Active Visual Oddball dataset.
    
    Parameters
    ----------
    subject_id_or_dir : str
        Subject directory name (P3) or subject ID (AVO)
    dataset_dir_or_obj : str or object
        Dataset directory (P3) or dataset object (AVO)
    preprocessor : OddballPreprocessor
        Preprocessor instance
    logger : logging.Logger
        Logger for error reporting
    dataset_type : str, default 'P3'
        Type of dataset ('P3' or 'AVO')
        
    Returns
    -------
    tuple
        (data, labels) tuple or (None, None) if processing failed
    """
    try:
        if dataset_type == 'P3':
            eeg_file = os.path.join(
                dataset_dir_or_obj, subject_id_or_dir, 'eeg', 
                f'{subject_id_or_dir}_task-P3_eeg.set'
            )
            raw = load_raw(eeg_file, dataset_type)
            
            # Basic data validation
            raw_data_loaded = raw.get_data()
            if np.all(raw_data_loaded == 0) or np.std(raw_data_loaded) < 1e-10:
                raise ValueError(f"Invalid data for {subject_id_or_dir}: data is constant or zero")
        elif dataset_type == 'AVO':
            import mne
            all_files = [str(f) for f in dataset_dir_or_obj.get_files()]
            # Only include Visual Oddball (VO) runs
            vhdr_files = [
                f for f in all_files
                if f"sub-{subject_id_or_dir}" in f and 'visualoddball' in f and f.endswith('.vhdr')
            ]
            if not vhdr_files:
                return None, None
            
            # Concatenate all runs/files for the subject
            raws = [load_raw(f, dataset_type) for f in vhdr_files]
            for raw_obj in raws:
                raw_obj.load_data()
            raw = mne.concatenate_raws(raws) if len(raws) > 1 else raws[0]
        else:
            raise ValueError("Unknown dataset_type: must be 'P3' or 'AVO'")

        # Process data
        windows = preprocessor.transform(raw)

        # Handle our custom ManualWindowsDataset
        if hasattr(windows, 'data') and hasattr(windows, 'labels'):
            # Custom dataset - direct access to data and labels
            data = windows.data
            labels = windows.labels
        else:
            # Original braindecode dataset - use indexing
            data = np.stack([windows[i][0] for i in range(len(windows))])
            labels = np.array([windows[i][1] for i in range(len(windows))])
            if labels.ndim > 1:
                labels = np.argmax(labels, axis=1)
            labels = labels.squeeze()

        return data, labels

    except Exception as e:
        if dataset_type == 'P3':
            log_error(logger, "P3", subject_id_or_dir, e)
        else:
            log_error(logger, "Active Visual Oddball", f"sub-{subject_id_or_dir}", e)
        return None, None
