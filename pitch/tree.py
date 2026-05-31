"""Decision-tree logic extraction from IG attributions.

Converts continuous IG scores into discrete regulatory rules, following the
paper's recipe:

* the top ``100 - percentile`` percent of attribution for the focus feature is
  the positive class (default: top 10%); the rest is background;
* a CART :class:`~sklearn.tree.DecisionTreeClassifier` is fit on the
  (standardised) feature matrix with ``max_depth=4`` and a 4x weight on the
  positive minority class (matching the manuscript);
* leaf rules are extracted as root-to-leaf threshold conjunctions, each with
  its precision ``TP / (TP + FP)`` and Gini impurity.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.tree import DecisionTreeClassifier


def label_from_ig(attr_column, percentile: int = 90):
    """Binarise an IG attribution column: top ``(100-percentile)%`` -> class 1.

    ``percentile=90`` selects the top 10% (strong positive dependence);
    ``percentile=10`` with ``lower=True`` would instead select the bottom 10%
    (used for the negative-attribution control).
    """
    thr = np.percentile(attr_column, percentile)
    return np.where(attr_column > thr, 1, 0), float(thr)


def fit_tree(X, y, *, max_depth: int = 4, min_samples_leaf: int = 5,
             max_leaf_nodes=14, pos_class_weight=4.0,
             random_state: int = 42) -> DecisionTreeClassifier:
    """Fit the regularised CART classifier used throughout PITCH.

    Parameters
    ----------
    X, y : array-like
        Standardised features and the binary IG-derived class labels.
    max_depth, min_samples_leaf, max_leaf_nodes :
        Regularisation that keeps the extracted Boolean logic shallow and
        human-readable (defaults match the paper: depth 4).
    pos_class_weight : float or None
        Weight on the positive (minority) class. ``4.0`` matches the paper's
        Methods; pass ``None`` for an unweighted tree.
    random_state : int
        Seed for the CART split search.
    """
    class_weight = None if pos_class_weight is None else {0: 1.0, 1: float(pos_class_weight)}
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_leaf_nodes=max_leaf_nodes,
        class_weight=class_weight,
        random_state=random_state,
    )
    clf.fit(X, y)
    return clf


@dataclass
class LeafRule:
    """One decision-tree leaf as an interpretable rule.

    conditions : list[str]
        Root-to-leaf threshold conjunction (e.g. ``["Paxillin > 1.01", ...]``).
    n_samples / n_positive : int
        Fit-set samples reaching the leaf, and how many are the positive class.
    precision : float
        Rule purity ``n_positive / n_samples`` (the paper's per-node P/S label).
    gini : float
        Gini impurity at the leaf.
    predicted_class : int
        Majority class (1 = target zone).
    """

    node_id: int
    conditions: list[str]
    n_samples: int
    n_positive: int
    precision: float
    gini: float
    predicted_class: int


def extract_rules(clf: DecisionTreeClassifier, feature_names) -> list[LeafRule]:
    """Return one :class:`LeafRule` per leaf as a root-to-leaf condition list."""
    t = clf.tree_
    feature_names = list(feature_names)
    rules: list[LeafRule] = []

    def recurse(node, conditions):
        """Recursively walk the tree, emitting a LeafRule at each leaf."""
        left, right = t.children_left[node], t.children_right[node]
        if left == -1:  # leaf
            counts = t.value[node][0]
            n_samples = int(t.n_node_samples[node])
            n_pos = int(counts[1]) if len(counts) > 1 else 0
            total_count = float(counts.sum())
            precision = (counts[1] / total_count) if (len(counts) > 1 and total_count) else 0.0
            rules.append(LeafRule(
                node_id=int(node),
                conditions=list(conditions),
                n_samples=n_samples,
                n_positive=n_pos,
                precision=float(precision),
                gini=float(t.impurity[node]),
                predicted_class=int(np.argmax(counts)),
            ))
            return
        name = feature_names[t.feature[node]]
        thr = t.threshold[node]
        recurse(left, conditions + [f"{name} <= {thr:.3f}"])
        recurse(right, conditions + [f"{name} > {thr:.3f}"])

    recurse(0, [])
    return rules


def positive_leaf_summary(rules: list[LeafRule]) -> dict:
    """Aggregate stats over the class-1 (target) leaves."""
    pos = [r for r in rules if r.predicted_class == 1]
    if not pos:
        return {"n_positive_leaves": 0, "best_precision": 0.0, "mean_precision": 0.0}
    precisions = [r.precision for r in pos]
    return {
        "n_positive_leaves": len(pos),
        "best_precision": max(precisions),
        "mean_precision": float(np.mean(precisions)),
        "best_rule": max(pos, key=lambda r: r.precision),
    }
