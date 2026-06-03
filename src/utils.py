import h5py
import numpy as np

def exists(obj):
    return obj is not None

def has_method(obj, method_name):
    return hasattr(obj, method_name) and callable(getattr(obj, method_name))


def interpolate_1d(x, y, x_new, method='linear'):
    return np.interp(x_new, x, y, left=0.0, right=0.0)