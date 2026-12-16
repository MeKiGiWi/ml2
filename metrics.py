import numpy as np
from sklearn import metrics as sk


def accuracy(y_true, y_pred):
    return np.mean(np.asarray(y_true) == np.asarray(y_pred))


def precision(y_true, y_pred, pos_label=1):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    predicted_positive = np.count_nonzero(y_pred == pos_label)
    true_positive = np.count_nonzero((y_true == pos_label) & (y_pred == pos_label))
    return true_positive / predicted_positive if predicted_positive else 0.0


def recall(y_true, y_pred, pos_label=1):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    actual_positive = np.count_nonzero(y_true == pos_label)
    true_positive = np.count_nonzero((y_true == pos_label) & (y_pred == pos_label))
    return true_positive / actual_positive if actual_positive else 0.0


def f1(y_true, y_pred, pos_label=1):
    p = precision(y_true, y_pred, pos_label)
    r = recall(y_true, y_pred, pos_label)
    return 2 * p * r / (p + r) if p + r else 0.0


def binary_counts(y_true, scores, pos_label=1):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    if y_true.ndim != 1 or scores.ndim != 1 or len(y_true) != len(scores) or not len(y_true):
        raise ValueError("Expected non-empty one-dimensional arrays of equal length")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    positive = y_true[order] == pos_label
    group_ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    true_positive = np.cumsum(positive)[group_ends]
    false_positive = group_ends + 1 - true_positive
    return true_positive, false_positive, sorted_scores[group_ends]


def roc_curve(y_true, scores, pos_label=1):
    tp, fp, thresholds = binary_counts(y_true, scores, pos_label)
    tpr = np.r_[0, tp] / tp[-1] if tp[-1] else np.full(len(tp) + 1, np.nan)
    fpr = np.r_[0, fp] / fp[-1] if fp[-1] else np.full(len(fp) + 1, np.nan)
    return fpr, tpr, np.r_[np.inf, thresholds]


def trapezoid_area(x, y):
    return np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)


def roc_auc(y_true, scores, pos_label=1):
    fpr, tpr, _ = roc_curve(y_true, scores, pos_label)
    return trapezoid_area(fpr, tpr)


def pr_curve(y_true, scores, pos_label=1):
    tp, fp, thresholds = binary_counts(y_true, scores, pos_label)
    p = tp / (tp + fp)
    r = tp / tp[-1] if tp[-1] else np.ones(len(tp))
    return np.r_[p[::-1], 1.0], np.r_[r[::-1], 0.0], thresholds[::-1]


def pr_auc(y_true, scores, pos_label=1):
    p, r, _ = pr_curve(y_true, scores, pos_label)
    return trapezoid_area(r[::-1], p[::-1])


def classification_metrics(y_true, probability, threshold=0.5):
    prediction = (np.asarray(probability) >= threshold).astype(int)
    p, r, _ = sk.precision_recall_curve(y_true, probability)
    return {
        "ROC_AUC": sk.roc_auc_score(y_true, probability),
        "Accuracy": sk.accuracy_score(y_true, prediction),
        "Precision": sk.precision_score(y_true, prediction, zero_division=0),
        "Recall": sk.recall_score(y_true, prediction, zero_division=0),
        "F1": sk.f1_score(y_true, prediction, zero_division=0),
        "AUC_PR": sk.auc(r, p),
        "AP": sk.average_precision_score(y_true, probability),
    }


def validate_metrics(y_true=None, probability=None, threshold=0.5):
    examples = [
        ("ideal", [0, 0, 1, 1], [0, 0, 1, 1], 1),
        ("wrong", [0, 0, 1, 1], [1, 1, 0, 0], 1),
        ("all zero", [0, 0, 1, 1], [0, 0, 0, 0], 1),
        ("all one", [0, 0, 1, 1], [1, 1, 1, 1], 1),
        ("no positives", [0, 0, 0], [1, 0, 1], 1),
        ("no TP", [0, 1, 0], [1, 0, 0], 1),
        ("label 0", [0, 0, 1, 1], [0, 1, 1, 1], 0),
        ("strings", ["no", "yes", "yes"], ["yes", "yes", "no"], "yes"),
    ]
    rows = []
    for name, y, pred, label in examples:
        own = [accuracy(y, pred), precision(y, pred, label), recall(y, pred, label), f1(y, pred, label)]
        reference = [
            sk.accuracy_score(y, pred),
            sk.precision_score(y, pred, pos_label=label, zero_division=0),
            sk.recall_score(y, pred, pos_label=label, zero_division=0),
            sk.f1_score(y, pred, pos_label=label, zero_division=0),
        ]
        np.testing.assert_allclose(own, reference)
        rows.append({"case": name, "Accuracy": own[0], "Precision": own[1], "Recall": own[2], "F1": own[3]})
    curve_examples = [
        ("ideal", [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]),
        ("reversed", [0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]),
        ("constant", [0, 0, 1, 1], [0.5] * 4),
        ("ties", [0, 1, 0, 1], [0.1, 0.8, 0.8, 0.6]),
    ]
    curve_rows = []
    for name, y, scores in curve_examples:
        own_roc = roc_curve(y, scores)
        ref_roc = sk.roc_curve(y, scores, drop_intermediate=False)
        own_pr = pr_curve(y, scores)
        ref_pr = sk.precision_recall_curve(y, scores, drop_intermediate=False)
        for own, reference in zip(own_roc + own_pr, ref_roc + ref_pr):
            np.testing.assert_allclose(own, reference)
        own_auc, own_pr_auc = roc_auc(y, scores), pr_auc(y, scores)
        np.testing.assert_allclose(own_auc, sk.roc_auc_score(y, scores))
        np.testing.assert_allclose(own_pr_auc, sk.auc(ref_pr[1], ref_pr[0]))
        curve_rows.append({
            "case": name, "ROC_AUC": own_auc, "AUC_PR": own_pr_auc,
            "Average_precision": sk.average_precision_score(y, scores),
        })
    assert np.isclose(roc_auc([0, 1, 0, 1], [0.1, 0.8, 0.8, 0.6]), 0.625)
    assert np.isclose(pr_auc([0, 1, 0, 1], [0.1, 0.8, 0.8, 0.6]), 2 / 3)
    assert np.isnan(roc_auc([1, 1], [0.4, 0.7]))
    assert np.isnan(roc_auc([0, 0], [0.4, 0.7]))
    if y_true is not None and probability is not None:
        prediction = np.asarray(probability) >= threshold
        own = [
            accuracy(y_true, prediction), precision(y_true, prediction),
            recall(y_true, prediction), f1(y_true, prediction),
            roc_auc(y_true, probability), pr_auc(y_true, probability),
        ]
        reference = classification_metrics(y_true, probability, threshold)
        expected = [reference[name] for name in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "AUC_PR"]]
        np.testing.assert_allclose(own, expected, atol=1e-12)
    return rows, curve_rows
