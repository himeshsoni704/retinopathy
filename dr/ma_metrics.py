"""Native-grid MA evaluation. Checkpoint and threshold selection use development only."""
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

MATCHING_RULES = ("legacy_greedy", "max_cardinality_v2")

BUDGETS = (.5, 1, 2, 4, 8)
CUTS = np.unique(np.r_[np.geomspace(.0001, .05, 13), np.linspace(.05, .95, 37),
                       [.975, .99, .995, .999, 1., np.inf]])
DEV_CUTS = CUTS[::4]
DEV_CUTS = np.unique(np.r_[DEV_CUTS, .5, np.inf])
DENSE_CUTS = np.unique(np.r_[CUTS, np.arange(.85,.999,.005), .9995,.9999,.99999])


def _matches(pred, y, x, truths, matching="legacy_greedy"):
    if matching not in MATCHING_RULES:
        raise ValueError(f"Unknown matching rule: {matching}")
    positive = pred[y, x] > 0
    pairs, areas = np.unique(np.column_stack((pred[y[positive], x[positive]], truths[positive])),
                             axis=0, return_counts=True)
    if matching == "max_cardinality_v2":
        if not len(pairs):
            return set()
        # Compact the graph: never allocate by the image's largest component ID.
        _, left = np.unique(pairs[:,0], return_inverse=True)
        right_ids, right = np.unique(pairs[:,1], return_inverse=True)
        graph = csr_matrix((np.ones(len(left),np.int8),(left,right)),
                           shape=(int(left.max())+1,len(right_ids)))
        assigned = maximum_bipartite_matching(graph, perm_type="column")
        return set(right_ids[assigned[assigned>=0]].tolist())
    used, found = set(), set()
    for i in np.argsort(-areas, kind="stable"):
        a, b = pairs[i]
        if a not in used and b not in found:
            used.add(a)
            found.add(b)
    return found


def matched_ids(score, target, cut, *, matching="legacy_greedy"):
    labels, _ = ndimage.label(target)
    if np.isinf(cut):
        return set()
    y, x = np.nonzero(target)
    pred, _ = ndimage.label(score >= cut)
    return _matches(pred, y, x, labels[y, x], matching)


def component_counts(score, target, cuts, *, matching="legacy_greedy"):
    """Overlap-based one-to-one matching; explicit version, 4-connectivity."""
    if matching not in MATCHING_RULES:
        raise ValueError(f"Unknown matching rule: {matching}")
    if score.shape != target.shape or not np.isfinite(score).all():
        raise ValueError("Expected registered finite lesion scores")
    labels, n = ndimage.label(target)
    y, x = np.nonzero(target)
    truths = labels[y, x]
    rows = []
    for cut in cuts:
        if np.isinf(cut):
            rows.append((0, 0, n))
            continue
        pred, count = ndimage.label(score >= cut)
        found = _matches(pred, y, x, truths, matching)
        rows.append((len(found), count-len(found), n))
    return np.asarray(rows, dtype=np.int64)


def operating_indices(summed, n_images, cuts):
    """Best empirical sensitivity under each cap, with deterministic conservative ties."""
    if not n_images or not len(cuts) or summed[0, 2] == 0:
        raise ValueError("FROC calibration requires annotated lesions and evaluable images")
    return [max(np.flatnonzero(summed[:, 1] <= limit*n_images),
                key=lambda i: (summed[i, 0], -summed[i, 1], cuts[i])) for limit in BUDGETS]


def pixel_counts(score, mask, field, cut, bins=4096):
    score = score[field]
    mask = mask[field]
    if not np.isfinite(score).all():
        raise FloatingPointError("Nonfinite MA pixel scores within the retinal field")
    indices = np.minimum((np.clip(score, 0, 1)*bins).astype(np.int32), bins-1)
    h_pos = np.bincount(indices[mask], minlength=bins)
    h_neg = np.bincount(indices[~mask], minlength=bins)
    pred = score >= cut
    return np.array([(pred & mask).sum(), (pred & ~mask).sum(), (~pred & mask).sum()]), h_pos, h_neg


def pixel_summary(counts, positive, negative):
    tp, fp, fn = counts
    ct, cf = np.cumsum(positive[::-1]), np.cumsum(negative[::-1])
    precision = np.divide(ct, ct+cf, out=np.zeros_like(ct, dtype=float), where=(ct+cf)>0)
    return dict(pixel_dice=2*tp/(2*tp+fp+fn) if tp+fp+fn else 0.,
                pixel_precision=tp/(tp+fp) if tp+fp else 0.,
                pixel_recall=tp/(tp+fn) if tp+fn else float("nan"),
                pixel_pr_auc_binned=float((precision*positive[::-1]).sum()/ct[-1])
                if ct[-1] else float("nan"))


def bootstrap_locked(counts, patients, repetitions, seed):
    """Bootstrap locked-threshold lesion sensitivity by patient or recorded eye identifier."""
    groups, ids = np.unique(patients, return_inverse=True)
    values = np.zeros((len(groups), *counts.shape[1:]), dtype=np.int64)
    np.add.at(values, ids, counts)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(len(groups), size=(repetitions, len(groups)))].sum(axis=1)
    denominator = samples[..., 2]
    rates = np.divide(samples[..., 0], denominator, where=denominator>0,
                      out=np.full(denominator.shape, np.nan))
    return np.nanquantile(rates, [.025, .975], axis=0)


def paired_sensitivity_delta(candidate, baseline, patients, repetitions, seed):
    if not np.array_equal(candidate[..., 2], baseline[..., 2]):
        raise ValueError("Cannot compare different native ground-truth denominators")
    delta = candidate.copy()
    delta[..., 0] -= baseline[..., 0]
    totals = delta.sum(axis=0)
    return (totals[:, 0]/totals[:, 2],
            bootstrap_locked(delta, patients, repetitions, seed))


def bootstrap_pixels(pixels, patients, repetitions, seed):
    """Cluster intervals without retaining any full-resolution probability maps."""
    groups, ids = np.unique(patients, return_inverse=True)
    packed = [np.stack(values) for values in zip(*pixels)]
    sums = []
    for values in packed:
        group = np.zeros((len(groups), values.shape[1]), np.int64)
        np.add.at(group, ids, values)
        sums.append(group)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(groups), size=(repetitions, len(groups)))
    rows = [pixel_summary(*(group[indices].sum(axis=0) for group in sums)) for indices in draws]
    return {key: np.nanquantile([row[key] for row in rows], [.025,.975]) for key in rows[0]}
