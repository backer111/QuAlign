"""Lossless JSON metadata conversion; no model or optimizer behavior changes."""
from pathlib import Path
import json
import numpy as np
import torch


def metadata_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (torch.device, torch.dtype, Path)):
        return str(value)
    raise TypeError('Unsupported experiment metadata type: ' + type(value).__name__)


def serializable_config(config):
    return json.loads(json.dumps(config, default=metadata_default, allow_nan=False))


def verify_real_configuration():
    from controlled.train_reference import reference_params
    from controlled.train import prepare_data
    p = reference_params('WN18RR_v1', 'configuration_recording_probe_only', 'paper3')
    train, valid, mapping = prepare_data(p)
    config = {key: value for key, value in vars(p).items() if not callable(value)}
    observed = serializable_config(config)
    if observed['device'] != str(p.device) or observed['max_label_value'] != p.max_label_value.tolist():
        raise ValueError('Device/label metadata changed its meaning')
    fixture = serializable_config({'device': torch.device('cpu'), 'dtype': torch.float32,
        'labels': np.array([2, 3], dtype=np.int64), 'count': np.int64(7), 'weight': np.float32(.5),
        'path': Path('support/train.txt')})
    if fixture['labels'] != [2, 3] or fixture['count'] != 7 or fixture['weight'] != .5:
        raise ValueError('Numeric metadata conversion lost values')
    report = {'passed': True, 'real_configuration_serializable': True,
              'maximum_labels_roundtrip_exact': True, 'device_roundtrip_exact': True,
              'native_numeric_values_retained': True, 'model_or_optimizer_updated': False}
    Path('audit/node-role-config-recording-v2-verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    verify_real_configuration()
