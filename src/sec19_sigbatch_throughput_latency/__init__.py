"""Batch signature latency model (initial implementation).

The model keeps two coefficients that describe a straight cost per batch and
answers every batch size from them. Narrow batch ranges are tracked closely;
very wide ranges show a bias that grows with the batch size.
"""

import struct

_MAGIC = b"SB1"
_TERMS = 2


def _solve(matrix, vector):
    size = len(vector)
    aug = [list(matrix[row]) + [float(vector[row])] for row in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        aug[col] = [value / divisor for value in aug[col]]
        for row in range(size):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                aug[row] = [left - factor * right for left, right in zip(aug[row], aug[col])]
    return [aug[row][size] for row in range(size)]


def _features(batch):
    x = float(batch)
    return (1.0, x)


def fit(samples):
    matrix = [[0.0] * _TERMS for _ in range(_TERMS)]
    vector = [0.0] * _TERMS
    for batch, latency in samples:
        features = _features(batch)
        y = float(latency)
        for left in range(_TERMS):
            for right in range(_TERMS):
                matrix[left][right] += features[left] * features[right]
            vector[left] += features[left] * y
    coefficients = _solve(matrix, vector)
    if coefficients is None:
        coefficients = [0.0] * _TERMS
    return {"coefficients": [float(value) for value in coefficients]}


def score(model, queries):
    coefficients = model["coefficients"]
    out = []
    for query in queries:
        features = _features(query)
        out.append(sum(coefficients[i] * features[i] for i in range(_TERMS)))
    return out


def serialize(model):
    coefficients = model["coefficients"]
    return _MAGIC + struct.pack(">dd", float(coefficients[0]), float(coefficients[1]))


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported latency model format")
    values = struct.unpack(">dd", data[3:19])
    return {"coefficients": [float(value) for value in values]}