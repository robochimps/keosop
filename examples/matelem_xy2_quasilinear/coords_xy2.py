import numpy as np
from keosop.sing.revad import dot, norm


def internal_to_cartesian(q):
    r1, r2, theta = q
    a = np.pi - theta
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [r1 * np.cos(a / 2), 0.0, r1 * np.sin(a / 2)],
            [r2 * np.cos(a / 2), 0.0, -r2 * np.sin(a / 2)],
        ],
        dtype=object,
    )


def cartesian_to_internal(xyz):
    O, D1, D2 = xyz
    v1 = D1 - O
    v2 = -(D2 - O)
    r1 = norm(v1)
    r2 = norm(v2)
    return np.array([r1, r2, np.arccos(dot(v1, v2) / (r1 * r2))], dtype=object)
