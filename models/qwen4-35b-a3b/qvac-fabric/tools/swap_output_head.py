#!/usr/bin/env python3
"""Write a copy of a GGUF file whose output.weight is the original BF16 tensor instead of the quantized one.

Nothing else changes: metadata and every other tensor are copied byte for byte.
  extract: swap_output_head.py extract model-00032-of-00033.safetensors head.bf16
  swap:    swap_output_head.py swap in.gguf head.bf16 out.gguf     (needs gguf-py on PYTHONPATH)
"""
import hashlib, json, os, struct, sys

NAME, SHAPE = 'lm_head.weight', [248320, 2048]


def extract(src, dst):
    with open(src, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        t = json.loads(f.read(n))[NAME]
        assert t['dtype'] == 'BF16' and t['shape'] == SHAPE, t
        a, b = t['data_offsets']
        f.seek(8 + n + a)
        data = f.read(b - a)
    assert len(data) == 2 * SHAPE[0] * SHAPE[1]
    open(dst, 'wb').write(data)
    print(dst, len(data), hashlib.sha256(data).hexdigest())


def swap(src, head, dst):
    from gguf import GGUFReader, GGMLQuantizationType
    r = GGUFReader(src)
    al, start = r.alignment, r.data_offset
    ts = sorted(r.tensors, key=lambda t: t.data_offset)
    i = next(k for k, t in enumerate(ts) if t.name == 'output.weight')
    old = ts[i]
    assert [int(x) for x in old.shape] == SHAPE[::-1]
    pad = lambda n: (n + al - 1) // al * al
    new = open(head, 'rb').read()
    assert len(new) == 2 * SHAPE[0] * SHAPE[1]
    delta = pad(len(new)) - pad(int(old.n_bytes))
    header = bytearray(open(src, 'rb').read(start))
    # tensor info on disk: name length, name, n_dims, dims, type (u32), offset (u64)
    for k, t in enumerate(ts):
        pos = int(t.field.offset) + 8 + len(t.name.encode()) + 4 + 8 * len(t.shape)
        typ, off = struct.unpack_from('<IQ', header, pos)
        assert typ == int(t.tensor_type) and off + start == int(t.data_offset), t.name
        if k == i:
            struct.pack_into('<I', header, pos, int(GGMLQuantizationType.BF16))
        if k > i:
            struct.pack_into('<Q', header, pos + 4, off + delta)
    a = int(old.data_offset)
    b = a + pad(int(old.n_bytes))
    with open(src, 'rb') as f, open(dst, 'xb') as o:
        o.write(header)
        def copy(p, n):
            f.seek(p)
            while n > 0:
                c = f.read(min(n, 1 << 24))
                if not c:
                    break
                o.write(c); n -= len(c)
        copy(start, a - start)
        o.write(new + b'\0' * (pad(len(new)) - len(new)))
        copy(b, os.path.getsize(src) - b)
    q = {t.name: t for t in GGUFReader(dst).tensors}
    assert len(q) == len(ts) and q['output.weight'].tensor_type == GGMLQuantizationType.BF16
    for t in ts:
        got = q[t.name].data.tobytes()
        assert got == (new if t is old else t.data.tobytes()), t.name
    print('ok:', len(ts), 'tensors, only output.weight changed:', old.tensor_type.name, '-> BF16')


if __name__ == '__main__':
    {'extract': extract, 'swap': swap}[sys.argv[1]](*sys.argv[2:])
