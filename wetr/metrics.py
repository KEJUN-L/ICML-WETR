import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score


def classification(truth, guesses, labels, original_mer=False):
    acc = accuracy_score(truth, guesses)
    if original_mer:
        hits = np.array(
            [sum(t == p == label for t, p in zip(truth, guesses)) for label in labels]
        )
        totals = np.array([truth.count(label) for label in labels])
        recall = hits / (totals + 1e-7)
        war, uar = float(recall @ (totals / totals.sum())), float(recall.mean())
    else:
        war = acc
        uar = recall_score(
            truth, guesses, labels=list(labels), average="macro", zero_division=0
        )
    return dict(
        war=100 * war,
        uar=100 * uar,
        f1_weighted=100 * f1_score(truth, guesses, average="weighted", zero_division=0),
        f1_macro=100
        * f1_score(
            truth, guesses, labels=list(labels), average="macro", zero_division=0
        ),
    )


def evaluate(dataset, truth, guesses, labels):
    if dataset != "ch_sims":
        return classification(truth, guesses, labels, original_mer=dataset == "mer23")
    result = {}
    for count, selected, classes in [
        (
            2,
            [i for i, target in enumerate(truth) if target != "neutral"],
            ("negative", "positive"),
        ),
        (3, list(range(len(truth))), labels),
    ]:
        actual = [truth[i] for i in selected]
        predicted = [guesses[i] for i in selected]
        metrics = classification(actual, predicted, classes)
        result.update(
            {
                f"acc{count}": metrics["war"],
                f"f1_{count}_weighted": metrics["f1_weighted"],
                f"f1_{count}_macro": metrics["f1_macro"],
            }
        )
    return result


def fold_mean(folds):
    if len(folds) != 5 or set(folds) != set(range(1, 6)):
        raise ValueError("五折聚合要求五个不同的完整官方测试折")
    return {key: sum(folds[fold][key] for fold in folds) / 5 for key in folds[1]}
