"""Batch signature latency model.

A signature batch costs a fixed verification overhead, a per-signature
charge and an additional superlinear batching term.  The measured latency is
therefore tracked accurately by a quadratic curve in the batch size::

    latency(b) = c0 + c1 * t + c2 * t**2,   t = b / scale

where ``scale`` is the largest batch present in the fitting samples.  Fitting
in scaled coordinates keeps the normal equations well conditioned even when
the batch range reaches several thousand (raw ``b**2`` features span many
orders of magnitude).  The scale is stored in the model blob so scoring uses
exactly the coordinate system the fit was solved in.

Only the Python standard library is used.  The serialized record is a compact
big-endian binary blob:

    magic ``b"SB2"`` (3 bytes) + four float64 values (scale, c0, c1, c2)
    => 35 bytes, comfortably below the 160-byte size ceiling.

The legacy 19-byte ``SB1`` format (magic + two float64 linear coefficients in
raw batch coordinates) is still readable by :func:`deserialize`.
"""

import math
import struct

_MAGIC = b"SB2"
_LEGACY_MAGIC = b"SB1"
_TERMS = 3


def _solve(matrix, vector):
    """Solve a dense linear system by Gauss-Jordan elimination.

    Returns ``None`` when the matrix is singular (no unique solution).
    """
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


def _normal_equations(samples, scale, terms):
    """Accumulate the least-squares normal equations for ``terms`` basis funcs.

    Basis functions are powers of the scaled batch coordinate ``t = b/scale``:
    ``(1, t, t**2)`` for three terms (quadratic), ``(1, t)`` for two (linear).
    """
    matrix = [[0.0] * terms for _ in range(terms)]
    vector = [0.0] * terms
    for batch, latency in samples:
        t = float(batch) / scale
        features = [1.0]
        power = 1.0
        for _ in range(1, terms):
            power *= t
            features.append(power)
        y = float(latency)
        for left in range(terms):
            fl = features[left]
            row = matrix[left]
            for right in range(terms):
                row[right] += fl * features[right]
            vector[left] += fl * y
    return matrix, vector


def fit(samples):
    """Fit the latency curve from ``(batch_size, measured_latency)`` pairs.

    The primary model is a quadratic least-squares fit.  Degenerate inputs
    (empty or collinear samples) fall back to a linear, then constant model so
    that a finite, scoreable model is always returned.
    """
    data = [(float(batch), float(latency)) for batch, latency in samples]
    if not data:
        return {"scale": 1.0, "coefficients": [0.0, 0.0, 0.0]}

    scale = max(batch for batch, _ in data)
    if not scale > 0.0 or not math.isfinite(scale):
        scale = 1.0

    matrix, vector = _normal_equations(data, scale, _TERMS)
    coefficients = _solve(matrix, vector)
    if coefficients is not None and all(math.isfinite(value) for value in coefficients):
        return {"scale": float(scale), "coefficients": [float(value) for value in coefficients]}

    # Degenerate geometry: drop the quadratic term and fit a line in t.
    matrix, vector = _normal_equations(data, scale, 2)
    linear = _solve(matrix, vector)
    if linear is not None and all(math.isfinite(value) for value in linear):
        return {"scale": float(scale),
                "coefficients": [float(linear[0]), float(linear[1]), 0.0]}

    # Last resort: predict the mean latency.
    mean_latency = sum(latency for _, latency in data) / len(data)
    return {"scale": float(scale), "coefficients": [float(mean_latency), 0.0, 0.0]}


def score(model, queries):
    """Predict latency for each batch size in ``queries``.

    Returns one Python ``float`` per query, in query order.
    """
    scale = float(model.get("scale", 1.0)) or 1.0
    coefficients = model["coefficients"]
    c0 = float(coefficients[0])
    c1 = float(coefficients[1]) if len(coefficients) > 1 else 0.0
    c2 = float(coefficients[2]) if len(coefficients) > 2 else 0.0
    out = []
    for query in queries:
        t = float(query) / scale
        predicted = c0 + c1 * t + c2 * t * t
        out.append(float(predicted))
    return out


def serialize(model):
    """Serialize the model to the compact deterministic ``SB2`` binary form."""
    scale = float(model["scale"])
    coefficients = model["coefficients"]
    return _MAGIC + struct.pack(
        ">dddd",
        scale,
        float(coefficients[0]),
        float(coefficients[1]),
        float(coefficients[2]),
    )


def deserialize(data):
    """Restore a model from :func:`serialize` bytes (or legacy ``SB1`` bytes)."""
    if data[:3] == _LEGACY_MAGIC:
        if len(data) < 19:
            raise ValueError("truncated SB1 latency model")
        intercept, slope = struct.unpack(">dd", data[3:19])
        # Legacy coefficients are in raw batch coordinates (features 1, x);
        # representing them with scale=1 and c2=0 reproduces score() exactly.
        return {"scale": 1.0, "coefficients": [float(intercept), float(slope), 0.0]}
    if data[:3] != _MAGIC:
        raise ValueError("unsupported latency model format")
    if len(data) < 35:
        raise ValueError("truncated SB2 latency model")
    scale, c0, c1, c2 = struct.unpack(">dddd", data[3:35])
    return {"scale": float(scale), "coefficients": [float(c0), float(c1), float(c2)]}
