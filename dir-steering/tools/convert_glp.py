#!/usr/bin/env -S uv run --with gguf python
"""Bind a known V4.1 GLP to its exact deployment Q2. Apply alpha at runtime."""
import argparse
import hashlib
import math
from pathlib import Path
import struct

from gguf import GGUFReader

# Key by the complete source file, not by self-reported checkpoint metadata.
# Sites match ds4_v41_intervention.h: 2 = residual, 3 = writer and fold.
PROFILES = {
    '9c66d47701e0ceb42c33906f2d3789c0f1f16b21e7d97185f20f7f3f09fbf5cf': dict(
        checkpoint='1017', revision='1bae0e1088993b9b82de08f59de5be5a34e42170',
        model_sha='f57e6c3e5e68c513249e1c472a2600bf59792ca78cacb7ac0531a6056376856e',
        hint='deepseek_v41', version=1, hook='residual_stream_post_layer',
        last_layer=39, alpha=0.75, site=2),
    # msuiche GLP-L40. DeepSeek's 1589ebaa updates only the README of 8108c1f4.
    '8361f1d18f88040a51b604b7c756559f3c4aae9b8f68faabad5f44bd17a6b633': dict(
        checkpoint='1214', revision='1589ebaad349c28fa53ee02584ff0b48c1728522',
        model_sha='72090daaef7e4337a7a2800cb9cc5a4293feadac97215a7bae8746ee4bc474c9',
        hint='dsv41-flash-1214', version=3, hook='hc_fold_pre_engram',
        last_layer=30, alpha=1.0, site=3),
}


def convert(source):
    profile = PROFILES.get(hashlib.sha256(source.read_bytes()).hexdigest())
    if not profile:
        raise ValueError('Unrecognized or damaged source vector')
    layers = range(1, profile['last_layer'] + 1)
    reader = GGUFReader(source)
    expected = {
        'general.architecture': 'controlvector',
        'controlvector.model_hint': profile['hint'],
        'glp.spec_version': profile['version'],
        'glp.mode': 'project',
        'glp.rank': 1,
        'glp.alpha_default': profile['alpha'],
        'glp.orthonormal': True,
        'glp.hook_point': profile['hook'],
        'glp.derived_at': profile['hook'],
        'glp.base_model': 'deepseek-ai/DeepSeek-V4.1-Flash-' + profile['checkpoint'],
        'glp.base_revision': profile['revision'],
        'glp.layer_ids_zero_based': ','.join(map(str, layers)),
    }
    for key, value in expected.items():
        if key not in reader.fields or reader.fields[key].contents() != value:
            raise ValueError(f'Incompatible GLP metadata: {key}')
    if [t.name for t in reader.tensors] != [f'direction.{i}' for i in layers]:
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
    header = struct.pack('<8s6IQ32s', b'DS41DIR\0', 1, 40, 5120, 1, profile['site'], 0,
                         sum(1 << i for i in layers), bytes.fromhex(profile['model_sha']))
    # The payload is dense by layer. Leave zero and the omitted tail inactive.
    return header + (bytes(5120*4) + payload).ljust(40*5120*4, b'\0')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = convert(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as out:  # Never overwrite an installed vector.
        out.write(result)
    print(f'{args.output}: {len(result)} bytes; set strength at runtime')
    print(f'SHA256 {hashlib.sha256(result).hexdigest()}')


if __name__ == '__main__':
    main()
