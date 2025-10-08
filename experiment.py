"""
Experiment logic for EEG experiments (LDA version)
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_auc_score

from data_utils import EEGBIDSDataset
from config import (
    P3_DATA_DIR, AVO_DATA_DIR, BATCH_SIZE, seeds, 
    VAL_SIZE, TEST_SIZE, classifier
)
from constants import COMMON_CHANNELS, P3_CHANNELS, AVO_CHANNELS
from preprocessor import OddballPreprocessor
from models import create_model, train_model, evaluate
from utils import run_experiment_with_seed, create_data_loaders, process_subject_data
from experiment_logger import log_error


def get_dataset_subjects(dataset_type, dataset_obj):
    if dataset_type == 'P3':
        return sorted([d for d in os.listdir(dataset_obj) if d.startswith('sub-')])
    elif dataset_type == 'AVO':
        all_files = [str(f) for f in dataset_obj.get_files()]
        all_subjects = sorted(list(set([f.split('sub-')[1][:3] for f in all_files if 'sub-' in f])))
        return all_subjects[:40]
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")


def process_dataset_subjects_with_indices(dataset_info, dataset_type, prefix, channels, logger,
                           all_data, all_labels, subject_ranges, subject_ids, start_idx):
    dataset_obj, subject_list = dataset_info
    preprocessor = OddballPreprocessor(channels, dataset_type=dataset_type)
    
    for subject_id in subject_list:
        data, labels = process_subject_data(subject_id, dataset_obj, preprocessor, logger, dataset_type=dataset_type)
        
        if data is not None and labels is not None:
            if labels.ndim > 1:
                labels = np.argmax(labels, axis=1)
            labels = labels.squeeze()
            
            all_data.append(data)
            all_labels.append(labels)
            end_idx = start_idx + len(data)
            subject_ranges.append((start_idx, end_idx))
            subject_ids.append(f"{prefix}_{subject_id}")
            start_idx = end_idx
    
    return start_idx


def run_experiment(datasets, training_mode, channels, logger, **kwargs):
    device = torch.device('cpu')
    
    p3_dir = kwargs.get('p3_dir', P3_DATA_DIR)
    avo_dir = kwargs.get('avo_dir', AVO_DATA_DIR) 
    exp_classifier = kwargs.get('classifier', classifier)
    exp_seeds = kwargs.get('seeds', seeds)
    
    if training_mode == 'separate':
        results = _run_separate_training(datasets, channels, logger, device, 
                                       p3_dir, avo_dir, exp_classifier, exp_seeds)
    else:
        results = _run_pooled_training(datasets, channels, logger, device,
                                     p3_dir, avo_dir, exp_classifier, exp_seeds)
    
    return results


def _run_separate_training(datasets, channels, logger, device, p3_dir, avo_dir, exp_classifier, exp_seeds):
    all_accuracies = {}
    trial_counts = {}
    prediction_details = {}
    all_true_labels = []
    all_predictions = []
    
    for dataset_type in datasets:
        if dataset_type == 'P3':
            dataset_dir = p3_dir
            subject_list = get_dataset_subjects('P3', p3_dir)
        elif dataset_type == 'AVO':
            dataset_dir = avo_dir
            avo_dataset = EEGBIDSDataset(data_dir=avo_dir, dataset='ds005863')
            subject_list = get_dataset_subjects('AVO', avo_dataset)
        
        preprocessor = OddballPreprocessor(channels, dataset_type=dataset_type)
        
        for i, subject in enumerate(subject_list):
            if dataset_type == 'P3':
                data, labels = process_subject_data(subject, dataset_dir, preprocessor, logger, dataset_type='P3')
                subject_key = subject
            else:
                data, labels = process_subject_data(subject, avo_dataset, preprocessor, logger, dataset_type='AVO')
                subject_key = f"sub-{subject}"
            
            if data is None:
                continue
            
            train_loader, val_loader, test_loader = create_data_loaders(data, labels)
            
            final_key = f"{dataset_type}_{subject_key}" if len(datasets) > 1 else subject_key
            trial_counts[final_key] = {
                'train': len(train_loader.dataset),
                'val': len(val_loader.dataset),
                'test': len(test_loader.dataset)
            }
            
            subject_accuracies_seed = []
            subject_details_seed = []
            subject_predictions_all = []
            subject_true_labels_all = []
            
            for seed in exp_seeds:
                details, model = run_experiment_with_seed(
                    train_loader, val_loader, test_loader, len(channels), device, seed, 
                    exp_classifier, print_model_summary=(i == 0 and seed == exp_seeds[0]),
                    return_details=True
                )
                subject_accuracies_seed.append(details['accuracy'])
                subject_details_seed.append(details)
                
                X_test = []
                y_test = []
                for batch_data in test_loader:
                    if len(batch_data) == 3:
                        batch_X, batch_y, _ = batch_data
                    else:
                        batch_X, batch_y = batch_data
                    X_test.append(batch_X.reshape(batch_X.shape[0], -1).numpy())
                    y_test.append(batch_y.numpy())
                X_test = np.concatenate(X_test)
                y_test = np.concatenate(y_test)
                predictions = model.predict(X_test)
                subject_predictions_all.extend(predictions)
                subject_true_labels_all.extend(y_test)
            
            final_key = f"{dataset_type}_{subject_key}" if len(datasets) > 1 else subject_key
            all_accuracies[final_key] = np.mean(subject_accuracies_seed)
            
            avg_correct = np.mean([d['correct_count'] for d in subject_details_seed])
            avg_incorrect = np.mean([d['incorrect_count'] for d in subject_details_seed])
            avg_total = np.mean([d['total_count'] for d in subject_details_seed])
            avg_precision = np.mean([d['precision'] for d in subject_details_seed])
            avg_recall = np.mean([d['recall'] for d in subject_details_seed])
            avg_f1 = np.mean([d['f1_score'] for d in subject_details_seed])
            auc_values = [d.get('auc', 0.5) for d in subject_details_seed]
            valid_auc_values = [auc for auc in auc_values if not np.isnan(auc)]
            avg_auc = np.mean(valid_auc_values) if valid_auc_values else 0.5
            
            print(f"Subject {final_key}: Acc {all_accuracies[final_key]:.1%}, AUC {avg_auc:.2f}")
            
            if subject_true_labels_all and subject_predictions_all:
                n_test_samples = len(subject_true_labels_all) // len(exp_seeds)
                tn, fp, fn, tp = confusion_matrix(
                    subject_true_labels_all[:n_test_samples],
                    subject_predictions_all[:n_test_samples]
                ).ravel()
            else:
                tp, tn, fp, fn = 0, 0, 0, 0

            prediction_details[final_key] = {
                'accuracy': avg_correct / avg_total if avg_total > 0 else 0,
                'correct_count': int(round(avg_correct)),
                'incorrect_count': int(round(avg_incorrect)),
                'total_count': int(round(avg_total)),
                'precision': avg_precision,
                'recall': avg_recall,
                'f1_score': avg_f1,
                'auc': avg_auc,
                'tp': int(tp),
                'tn': int(tn),
                'fp': int(fp),
                'fn': int(fn)
            }
            
            if subject_predictions_all and subject_true_labels_all:
                n_test_samples = len(subject_true_labels_all) // len(exp_seeds)
                all_predictions.extend(subject_predictions_all[:n_test_samples])
                all_true_labels.extend(subject_true_labels_all[:n_test_samples])
    
    return all_accuracies, trial_counts, prediction_details, all_true_labels, all_predictions


def _run_pooled_training(datasets, channels, logger, device, p3_dir, avo_dir, exp_classifier, exp_seeds):
    all_data = []
    all_labels = []
    subject_ranges = []
    subject_ids = []
    start_idx = 0
    confusion_true_labels = []
    confusion_predictions = []
    confusion_probabilities = []
    
    for dataset_type in datasets:
        if dataset_type == 'P3':
            subjects = get_dataset_subjects('P3', p3_dir)
            prefix = 'P3' if len(datasets) > 1 else ''
            start_idx = process_dataset_subjects_with_indices(
                (p3_dir, subjects), dataset_type, prefix, 
                channels, logger, all_data, all_labels, 
                subject_ranges, subject_ids, start_idx
            )
        elif dataset_type == 'AVO':
            avo_dataset = EEGBIDSDataset(data_dir=avo_dir, dataset='ds005863')
            subjects = get_dataset_subjects('AVO', avo_dataset)
            prefix = 'AVO' if len(datasets) > 1 else 'sub'
            start_idx = process_dataset_subjects_with_indices(
                (avo_dataset, subjects), dataset_type, prefix,
                channels, logger, all_data, all_labels,
                subject_ranges, subject_ids, start_idx
            )
    
    if not all_data:
        logger.error("No data available for training")
        return {}
    
    all_data = np.concatenate(all_data)
    all_labels = np.concatenate(all_labels)
    
    temp_size = VAL_SIZE + TEST_SIZE
    train_indices, temp_indices = train_test_split(
        range(len(all_data)), test_size=temp_size, stratify=all_labels
    )
    test_ratio = TEST_SIZE / temp_size
    val_indices, test_indices = train_test_split(
        temp_indices, test_size=test_ratio, stratify=all_labels[temp_indices]
    )
    
    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)
    test_indices = np.array(test_indices)
    
    train_dataset = TensorDataset(torch.FloatTensor(all_data[train_indices]), torch.LongTensor(all_labels[train_indices]))
    val_dataset = TensorDataset(torch.FloatTensor(all_data[val_indices]), torch.LongTensor(all_labels[val_indices]))
    test_dataset = TensorDataset(torch.FloatTensor(all_data[test_indices]), torch.LongTensor(all_labels[test_indices]))
    
    train_labels = all_labels[train_indices]
    class_counts = np.bincount(train_labels)
    print(f"Pooled training - Class distribution: {class_counts.tolist()}")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model_accuracies = {}
    model_details = {}
    for seed in exp_seeds:
        print(f"Training pooled model (datasets: {datasets}) with seed {seed} ...", flush=True)
        
        np.random.seed(seed)
        X_train = []
        y_train = []
        for batch_data in train_loader:
            if len(batch_data) == 3:
                batch_X, batch_y, _ = batch_data
            else:
                batch_X, batch_y = batch_data
            X_train.append(batch_X.reshape(batch_X.shape[0], -1).numpy())
            y_train.append(batch_y.numpy())
        X_train = np.concatenate(X_train)
        y_train = np.concatenate(y_train)
        
        model = create_model(len(channels), is_lda=True)
        model.fit(X_train, y_train)
        
        subject_accuracies = {}
        subject_details = {}
        for subject_idx, (s_start, s_end) in enumerate(subject_ranges):
            mask = (test_indices >= s_start) & (test_indices < s_end)
            subject_test_indices = test_indices[mask]
            if len(subject_test_indices) == 0:
                continue
            
            X_subj = all_data[subject_test_indices].reshape(len(subject_test_indices), -1)
            y_subj = all_labels[subject_test_indices]
            predictions = model.predict(X_subj)
            correct_count = np.sum(predictions == y_subj)
            total_count = len(y_subj)
            acc = correct_count / total_count
            
            try:
                y_proba = model.predict_proba(X_subj)[:, 1]
            except:
                y_proba = predictions
            
            tn, fp, fn, tp = confusion_matrix(y_subj, predictions).ravel()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            try:
                unique_labels = np.unique(y_subj)
                if len(unique_labels) < 2:
                    auc = 0.5
                else:
                    if np.any(np.isnan(y_proba)) or np.any(np.isinf(y_proba)):
                        auc = 0.5
                    else:
                        auc = roc_auc_score(y_subj, y_proba)
                        if np.isnan(auc):
                            auc = 0.5
            except Exception as e:
                auc = 0.5
            
            details = {
                'accuracy': acc,
                'correct_count': correct_count,
                'incorrect_count': total_count - correct_count,
                'total_count': total_count,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc': auc,
                'tp': int(tp),
                'tn': int(tn),
                'fp': int(fp),
                'fn': int(fn)
            }
            if seed == exp_seeds[0]:
                confusion_predictions.extend(predictions)
                confusion_true_labels.extend(y_subj)
                confusion_probabilities.extend(y_proba)
            
            subject_accuracies[subject_ids[subject_idx]] = acc
            subject_details[subject_ids[subject_idx]] = details
        
        model_accuracies[f"seed_{seed}"] = subject_accuracies
        model_details[f"seed_{seed}"] = subject_details
    
    final_accuracies = {}
    trial_counts = {}
    prediction_details = {}
    
    for subject_id in subject_ids:
        accs = [model_accuracies[f"seed_{seed}"].get(subject_id, 0) for seed in exp_seeds]
        if accs:
            final_accuracies[subject_id] = np.mean(accs)
            
        details_list = [model_details[f"seed_{seed}"].get(subject_id, {}) for seed in exp_seeds]
        if details_list and all(d for d in details_list):
            avg_correct = np.mean([d['correct_count'] for d in details_list])
            avg_incorrect = np.mean([d['incorrect_count'] for d in details_list])
            avg_total = np.mean([d['total_count'] for d in details_list])
            avg_precision = np.mean([d.get('precision', 0) for d in details_list])
            avg_recall = np.mean([d.get('recall', 0) for d in details_list])
            avg_f1 = np.mean([d.get('f1_score', 0) for d in details_list])
            auc_values = [d.get('auc', 0.5) for d in details_list]
            valid_auc_values = [auc for auc in auc_values if not np.isnan(auc)]
            avg_auc = np.mean(valid_auc_values) if valid_auc_values else 0.5
            
            avg_tp = np.mean([d.get('tp', 0) for d in details_list])
            avg_tn = np.mean([d.get('tn', 0) for d in details_list])
            avg_fp = np.mean([d.get('fp', 0) for d in details_list])
            avg_fn = np.mean([d.get('fn', 0) for d in details_list])

            prediction_details[subject_id] = {
                'accuracy': avg_correct / avg_total if avg_total > 0 else 0,
                'correct_count': int(round(avg_correct)),
                'incorrect_count': int(round(avg_incorrect)),
                'total_count': int(round(avg_total)),
                'precision': avg_precision,
                'recall': avg_recall,
                'f1_score': avg_f1,
                'auc': avg_auc,
                'tp': int(round(avg_tp)),
                'tn': int(round(avg_tn)),
                'fp': int(round(avg_fp)),
                'fn': int(round(avg_fn))
            }
            
        mask_train = np.isin(train_indices, range(*subject_ranges[subject_ids.index(subject_id)]))
        mask_val = np.isin(val_indices, range(*subject_ranges[subject_ids.index(subject_id)]))
        mask_test = np.isin(test_indices, range(*subject_ranges[subject_ids.index(subject_id)]))
        
        trial_counts[subject_id] = {
            'train': np.sum(mask_train),
            'val': np.sum(mask_val),
            'test': np.sum(mask_test)
        }
    
    return final_accuracies, trial_counts, prediction_details, confusion_true_labels, confusion_predictions, confusion_probabilities
