#!/usr/bin/env -S uv run --with gguf python
"""Convert the pinned 1017 GLP to DS41DIR; preserve directions, apply alpha at runtime.

The deployment model was independently checksum-verified by download-1017.sh.
This binds that exact Q2 digest, not an arbitrary model or the previous adapter.
"""
import argparse
import hashlib
import math
from pathlib import Path
import struct

from gguf import GGUFReader

SOURCE_SHA = '9c66d47701e0ceb42c33906f2d3789c0f1f16b21e7d97185f20f7f3f09fbf5cf'
MODEL_SHA = 'f57e6c3e5e68c513249e1c472a2600bf59792ca78cacb7ac0531a6056376856e'
REVISION = '1bae0e1088993b9b82de08f59de5be5a34e42170'
LAYERS = list(range(1, 40))


def convert(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Unrecognized or damaged source vector')
    reader = GGUFReader(source)
    expected = {
        'general.architecture': 'controlvector',
        'controlvector.model_hint': 'deepseek_v41',
        'glp.spec_version': 1,
        'glp.mode': 'project',
        'glp.rank': 1,
        'glp.alpha_default': 0.75,
        'glp.orthonormal': True,
        'glp.hook_point': 'residual_stream_post_layer',
        'glp.derived_at': 'residual_stream_post_layer',
        'glp.base_model': 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
        'glp.base_revision': REVISION,
        'glp.layer_ids_zero_based': ','.join(map(str, LAYERS)),
    }
    for key, value in expected.items():
        if key not in reader.fields or reader.fields[key].contents() != value:
            raise ValueError(f'Incompatible GLP metadata: {key}')
    if [t.name for t in reader.tensors] != [f'direction.{i}' for i in LAYERS]:
        raise ValueError('Missing, duplicated or reordered layers')
    rows = []
    for tensor in reader.tensors:
        if int(tensor.tensor_type) != 0 or list(tensor.shape) != [5120]:
            raise ValueError(f'Invalid tensor shape/type: {tensor.name}')
        row = tensor.data.astype('<f4', copy=False).tobytes()
        values = struct.unpack('<5120f', row)
        if not all(math.isfinite(x) for x in values) or abs(sum(x*x for x in values)-1) > 1e-4:
            raise ValueError(f'Nonfinite or nonunit direction: {tensor.name}')
        rows.append(row)
    payload = b''.join(rows)
    if hashlib.sha256(payload).hexdigest() != reader.fields['glp.content_sha256'].contents():
        raise ValueError('Tensor content digest mismatch')
    # Site 2 is the existing equal-HC-mean, pre-Engram residual projection.
    # Keep unit vectors unchanged: apply strength exactly once at runtime.
    # The publisher used 0.75; choose a lower strength if Q2 behavior regresses.
    header = struct.pack('<8s6IQ32s', b'DS41DIR\0', 1, 40, 5120, 1, 2, 0,
                         sum(1 << i for i in LAYERS), bytes.fromhex(MODEL_SHA))
    return header + bytes(5120*4) + payload  # Layer zero is explicitly inactive.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = convert(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as out:  # Never overwrite an installed vector.
        out.write(result)
    print(f'{args.output}: {len(result)} bytes; residual, layers 1–39; set strength at runtime')
    print(f'SHA256 {hashlib.sha256(result).hexdigest()}')
