#!/usr/bin/env -S uv run --no-project python
"""Convert only the pinned pqhaz 1017 data archive to a site-1 DS41DIR.

Source: https://huggingface.co/pqhaz/DeepSeek-V4.1-Flash-1017-heretic
Resolve REVISION/ablation_directions.pt and REVISION/ablation_spec.txt there.
No pickle deserialization or downloaded code is used. Opcode-only inspection of
this exact metadata established: projected -> FloatStorage '3', offset 0,
shape (40, 5120), stride (5120, 1), little-endian FP32. Hash pinning makes this
intentionally NOT a general PyTorch converter. Preserve the input files.

Rows 2..39 are copied verbatim, not renormalized or scaled. Site 1 projects the
attention writer, not the residual stream. The publisher's strength is 2.5;
strength belongs to runtime state, never this file. This does not reproduce the
publisher's FP8-grid re-encoding or establish behavior on local Q2 weights.
"""
import argparse
import hashlib
import io
import math
from pathlib import Path
import struct
import zipfile

REVISION = '12d58ad0878b5008e80d720251adb969a0069412'
SOURCE_SHA = '87e81bffab36b046786eb7a3888c8d12c69ddef145235e363e0d4fb2c8fe31b4'
SPEC_SHA = '238b1cdeb65b585ccb5ff22fa9cd91dddebc575726e348f73e5a97108ce77e3b'
METADATA_SHA = '2bb142115470f795d985a6c1f51a9b7423281a569d5dc9aeb957830ddeca7b99'
MODEL_SHA = 'f57e6c3e5e68c513249e1c472a2600bf59792ca78cacb7ac0531a6056376856e'
ROW_BYTES = 5120 * 4


def convert(source: Path, spec: Path) -> bytes:
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError('Unrecognized or damaged pqhaz directions archive')
    if hashlib.sha256(spec.read_bytes()).hexdigest() != SPEC_SHA:
        raise ValueError('Unrecognized or damaged pqhaz ablation spec')
    # Never unpickle metadata or extract archive paths to disk.
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if (hashlib.sha256(archive.read('directions/data.pkl')).hexdigest() != METADATA_SHA
                or archive.read('directions/byteorder') != b'little'):
            raise ValueError('Unexpected tensor layout or byte order')
        projected = archive.read('directions/data/3')
    if len(projected) != 40 * ROW_BYTES:
        raise ValueError('Unexpected projected storage size')
    for layer in range(2, 40):
        row = struct.unpack('<5120f', projected[layer * ROW_BYTES:(layer + 1) * ROW_BYTES])
        if not all(math.isfinite(x) for x in row) or abs(math.fsum(x*x for x in row) - 1) > 1e-4:
            raise ValueError(f'Nonfinite or nonunit projected row {layer}')
    header = struct.pack('<8s6IQ32s', b'DS41DIR\0', 1, 40, 5120, 1, 1, 0,
                         (1 << 40) - 4, bytes.fromhex(MODEL_SHA))
    return header + bytes(2 * ROW_BYTES) + projected[2 * ROW_BYTES:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = convert(args.source_directory / 'ablation_directions.pt',
                     args.source_directory / 'ablation_spec.txt')
    with args.output.open('xb') as output:  # Preserve every installed adapter.
        output.write(result)
    print(f'{args.output}: {len(result)} bytes; site 1, layers 2–39; strength separate')
    print(f'SHA256 {hashlib.sha256(result).hexdigest()}')


if __name__ == '__main__':
    main()
