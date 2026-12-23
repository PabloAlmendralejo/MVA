import os

import h5py
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

TP3_DIR = 'data'
if not os.path.exists('data/train.hdf5'):
    TP3_DIR = '../TPs/TP3'

PATHS = {
    'train': TP3_DIR + '/train.hdf5',
    'validation': TP3_DIR + '/validation.hdf5',
    'test': TP3_DIR + '/test.hdf5',
    'enroll': 'data/endroll.hdf5',
    'test_fewshot': 'data/test_fewshot.hdf5',
}

BASE_CLASSES = [0, 1, 2, 3, 4, 5]
NEW_CLASSES = [6, 7, 8, 9, 10, 11]
BASE_NAMES = {0: 'N-QAM16', 1: 'N-PSK8', 2: 'N-QPSK', 3: 'W-QAM16', 4: 'W-PSK8-V1', 5: 'W-PSK8-V2'}


def load_labels(name):
    with h5py.File(PATHS[name], 'r') as f:
        y = f['labels'][:].astype(np.int64)
        snr = f['snr'][:].astype(int)
    return y, snr


def load_split(name):
    with h5py.File(PATHS[name], 'r') as f:
        x = f['signaux'][:].astype(np.float32)
    x = np.ascontiguousarray(x.transpose(0, 2, 1))
    y, snr = load_labels(name)
    return x, y, snr


def to_complex(x):
    return x[:, 0] + 1j * x[:, 1]


def normalise(x):
    power = np.mean(x[:, 0] ** 2 + x[:, 1] ** 2, axis=1)
    x_normalised = x / np.sqrt(power).reshape(-1, 1, 1)
    return x_normalised.astype(np.float32)


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def accuracy_per_group(y_true, y_pred, group):
    result = {}
    for g in np.unique(group):
        selected = group == g
        result[int(g)] = accuracy(y_true[selected], y_pred[selected])
    return result


def confusion(y_true, y_pred, classes):
    n = len(classes)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            matrix[i, j] = np.sum((y_true == classes[i]) & (y_pred == classes[j]))
        matrix[i] = matrix[i] / matrix[i].sum()
    return matrix


def macro_f1(y_true, y_pred, classes):
    scores = []
    for c in classes:
        correct = np.sum((y_true == c) & (y_pred == c))
        total = np.sum(y_true == c) + np.sum(y_pred == c)
        scores.append(2 * correct / total)
    return float(np.mean(scores))


def mean_ci95(values):
    mean = np.mean(values)
    half_width = 1.96 * np.std(values, ddof=1) / np.sqrt(len(values))
    return float(mean), float(half_width)


def wilson_ci95(p, n):
    z = 1.96
    denominator = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominator
    return centre - half_width, centre + half_width


def nearest_prototype(support, y_support, query):
    classes = np.unique(y_support)
    distances = np.zeros((len(query), len(classes)))
    for j, c in enumerate(classes):
        prototype = support[y_support == c].mean(axis=0)
        distances[:, j] = np.sum((query - prototype) ** 2, axis=1)
    return classes[np.argmin(distances, axis=1)]


def shrinkage_lda(support, y_support, query):
    model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    model.fit(support, y_support)
    return model.predict(query)


def sample_support(y, k, rng, classes=NEW_CLASSES):
    chosen = []
    for c in classes:
        positions = np.where(y == c)[0]
        chosen.append(rng.choice(positions, k, replace=False))
    return np.concatenate(chosen)


def evaluate_episodes(methods, y_enroll, y_test, ks, n_draws=200, seed=0, classes=NEW_CLASSES):
    results = {}
    for name in methods:
        results[name] = np.zeros((len(ks), n_draws))
    for i, k in enumerate(ks):
        rng = np.random.default_rng([seed, k])
        for d in range(n_draws):
            chosen = sample_support(y_enroll, k, rng, classes)
            for name in methods:
                features_enroll, features_test, classifier = methods[name]
                y_pred = classifier(features_enroll[chosen], y_enroll[chosen], features_test)
                results[name][i, d] = accuracy(y_test, y_pred)
    return results


def cross_validate(features, y, classifier, n_folds=5, n_repeats=4, seed=0):
    correct = np.zeros((n_repeats, len(y)), dtype=bool)
    for r in range(n_repeats):
        rng = np.random.default_rng([seed, r])
        fold = np.zeros(len(y), dtype=int)
        for c in np.unique(y):
            positions = rng.permutation(np.where(y == c)[0])
            fold[positions] = np.arange(len(positions)) % n_folds
        for f in range(n_folds):
            train = fold != f
            valid = fold == f
            y_pred = classifier(features[train], y[train], features[valid])
            correct[r, valid] = y_pred == y[valid]
    return correct
