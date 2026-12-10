import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

def compute_abv(dataframe, col_cv_all, col_cv_qc):
    df=dataframe.copy()
    abv = np.sqrt(df[col_cv_all]**2 - df[col_cv_qc]**2)
    df['abv']=abv
    return (df)

def generate_unique_colors(n):
    """
    Generate n visually distinct colors using multiple qualitative palettes.
    """
    qualitative_palettes = [
        mpl.colormaps["tab20"].resampled(20),
        mpl.colormaps["tab20b"].resampled(20),
        mpl.colormaps["tab20c"].resampled(20),
        mpl.colormaps["tab10"].resampled(10),
        mpl.colormaps["Set3"].resampled(12),
        mpl.colormaps["Set2"].resampled(8),
        mpl.colormaps["Dark2"].resampled(8),
    ]
    colors = [palette(i) for palette in qualitative_palettes for i in range(palette.N)]
    if len(colors) >= n:
        return colors[:n]

    # fallback (should never trigger)
    return [mpl.colormaps["hsv"](i / n) for i in range(n)]

def get_scoring(y_true, y_score, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        'auc_roc':    roc_auc_score(y_true, y_score),
        'auc_pr':     average_precision_score(y_true, y_score),
        'accuracy':   accuracy_score(y_true, y_pred),
        'f1':         f1_score(y_true, y_pred),
        'mcc':        matthews_corrcoef(y_true, y_pred),
        'brier':      brier_score_loss(y_true, y_score),
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'ppv':        tp / (tp + fp) if (tp + fp) > 0 else 0,
        'npv':        tn / (tn + fn) if (tn + fn) > 0 else 0,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
    }

from sklearn.utils import resample

def plot_roc_curve_ci(y_test, y_prob, color, ax, label=None, n_boot=1000):
    """
    Plots the RAW empirical ROC curve (no interpolation), with bootstrapped AUC CI in the legend.
    """
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_mean, auc_lower, auc_upper = bootstrap_auc_stratified(y_test, y_prob, n_boot=n_boot)
    label = label or 'AUC'
    ax.plot(fpr, tpr, color=color, lw=2,
             label=f'{label} (AUC={auc_mean:.2f} [{auc_lower:.2f}-{auc_upper:.2f}])')