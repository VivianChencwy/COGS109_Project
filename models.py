"""
Model definitions for EEG experiments (LDA only)
"""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


def create_model(n_channels, is_lda=True, random_state=None, n_subjects=None, enable_subject_layer=None):
    return LDA()


def evaluate(model, loader, device, is_lda=True, subject_mapping=None, return_details=False):
    X = []
    y = []
    for batch_data in loader:
        if len(batch_data) == 3:
            batch_X, batch_y, _ = batch_data
        else:
            batch_X, batch_y = batch_data
        X.append(batch_X.reshape(batch_X.shape[0], -1).numpy())
        y.append(batch_y.numpy())
    X = np.concatenate(X)
    y = np.concatenate(y)
    predictions = model.predict(X)
    correct_count = np.sum(predictions == y)
    total_count = len(y)
    accuracy = correct_count / total_count
    
    if return_details:
        try:
            y_proba = model.predict_proba(X)[:, 1]
        except:
            y_proba = predictions
        
        precision = precision_score(y, predictions, average="binary", zero_division=0)
        recall = recall_score(y, predictions, average="binary", zero_division=0)
        f1 = f1_score(y, predictions, average="binary", zero_division=0)
        try:
            unique_labels = np.unique(y)
            if len(unique_labels) < 2:
                auc = 0.5
            else:
                if np.any(np.isnan(y_proba)) or np.any(np.isinf(y_proba)):
                    auc = 0.5
                else:
                    auc = roc_auc_score(y, y_proba)
                    if np.isnan(auc):
                        auc = 0.5
        except Exception as e:
            auc = 0.5
        
        return {
            "accuracy": accuracy,
            "correct_count": correct_count,
            "incorrect_count": total_count - correct_count,
            "total_count": total_count,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "auc": auc
        }
    return accuracy


def train_model(model, train_loader, val_loader, test_loader, device, is_lda=True, max_epochs=None):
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
    
    model.fit(X_train, y_train)
    return evaluate(model, test_loader, device, is_lda=True)
