"""Component-weighted radiance, preserving component and pixel axes."""
import numpy as np


def radiance_direct(Ecom, Rcom):
    weights, radiance = np.asarray(Ecom), np.asarray(Rcom)
    # Axis zero always identifies the four components. Scalar component
    # values gain trailing pixel axes before NumPy broadcasting.
    ndim = max(weights.ndim, radiance.ndim)
    if weights.ndim < ndim:
        weights = weights.reshape((weights.shape[0],) + (1,) * (ndim - weights.ndim) + weights.shape[1:])
    if radiance.ndim < ndim:
        radiance = radiance.reshape((radiance.shape[0],) + (1,) * (ndim - radiance.ndim) + radiance.shape[1:])
    return np.sum(weights * radiance, axis=0)


def radiance_scatter(Ecom, Rcom):
    return radiance_direct(Ecom, Rcom)
