"""Evaluation data adapters; MAT remains the default. Cent1 uses vehicles 0/1."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent


def load_test_data(source='mat'):
    if source.lower() == 'mat':
        return loadmat(ROOT/'testSet.mat')['validationData'], {
            'name':'mat', 'tl_pos':470., 'phase_time':(16,19,46), 'cycle':90}
    if source.lower() == 'cent1':
        path = ROOT/'Cent1/CF_pairs.mat'
        result = loadmat(path)['CF_pairs']
        for i, (data,) in enumerate(result):
            if data.shape[1] < 12 or len(data) < 2 or not np.isfinite(data[:, :12]).all():
                raise ValueError(f'Invalid Cent1 CF pair {i}')
            if not np.allclose(np.diff(data[:,5]), .04, atol=1e-7):
                raise ValueError(f'Invalid Cent1 time grid {i}')
        return result, {'name':'Cent1','tl_pos':310.,'phase_time':(5,8,35),
                        'cycle':90,'mat_path':str(path),'mat_key':'CF_pairs'}
    raise ValueError('TEST_DATA_SOURCE must be mat or Cent1')
