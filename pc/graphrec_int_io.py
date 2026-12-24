"""graphrec_int_io.py IN.qgr OUT.qgr [--copy] : a graphrec recording whose float32 inputs and outputs become the 16-bit integer tensors behind their
edge Convert ops (same names, their own scale and offset). `--copy` rewrites nothing: the output must equal the input."""
import sys, mmap, struct
F32, U16, WRITE, READ, NATIVE = 0x0232, 0x0416, 0, 1, 3
class IO:
    def __init__(s, src, out): s.b, s.p, s.o, s.q = src, 0, out, 0
    def put(s, d):
        if s.o: s.o.write(d)
        s.q += len(d)
    def al(s, a):
        s.p = (s.p + a - 1) // a * a; n = -s.q % a
        if n: s.put(b'\0' * n)
    def u32(s, new=None):
        v = struct.unpack_from('<I', s.b, s.p)[0]; s.p += 4; s.put(struct.pack('<I', v if new is None else new)); return v
    def u64(s, new=None):
        v = struct.unpack_from('<Q', s.b, s.p)[0]; s.p += 8; s.put(struct.pack('<Q', v if new is None else new)); return v
    def arr(s, n): s.al(8); d = s.b[s.p:s.p + n]; s.p += n; s.put(d); s.al(8); return d
    def str(s, new=None):
        n = struct.unpack_from('<I', s.b, s.p)[0]; s.p += 4
        if n == 0xFFFFFFFF: s.put(struct.pack('<I', n)); return None
        q = (s.p + 7) // 8 * 8; v = s.b[q:q + n]; w = v if new is None else new
        s.put(struct.pack('<I', len(w))); s.p = q; s.put(b'\0' * (-s.q % 8)); s.p += n + 1; s.put(w + b'\0'); s.al(8); return v
def quant(r, rank):
    r.u32(); e = r.u32()
    if e == 0: r.u32(); r.u32()
    elif e == 1: r.u32(); r.arr(8 * r.u32())
    elif e == 2: r.u32(); r.u32(); r.u32()
    elif e == 3:
        r.u32(); r.u32(); n = r.u32(); r.arr(4 * n)
        if r.u32(): r.arr(4 * n)
    elif e == 4: r.arr(4 * rank); r.arr(8 * r.u32())
    elif e == 5: r.u32(); r.arr(8 * r.u32()); r.u32(); r.u32(); w = 2 if r.u32() == 1 else 1; r.arr(w * r.u32())
    else: assert e == 0x7FFFFFFF, e
def meta(r, new):  # new: (type, name) or None
    r.al(8); ver = r.u32(); name = r.str(new and new[1]); ty = r.u32(new and new[0]); r.u32(); dt = r.u32(); rank = r.u32(); r.arr(4 * rank); quant(r, rank); r.u32(); dyn = r.u32()
    if ver == 2:
        if dyn: r.arr(rank)
        for _ in range(4): r.u32()
    return name, ty, dt
def data(r):
    n = r.u64(); m = r.u32()
    if m == 0: r.al(8)
    elif m == 2: r.u32(); r.al(8)
    else: assert m == 1, m; r.al(64); d = r.b[r.p:r.p + n]; r.p += n; r.put(d); r.al(8)
def ntensor(r, ch):
    i = r.u32(); r.u32()
    if not r.u32(): meta(r, ch.get(i))
    data(r); return i
def walk(src, out, change={}, drop_t=(), drop_n=()):
    r = IO(src, out); assert r.b[:8] == b'QGRREC01'; r.put(r.b[:8]); r.p = 8; r.u32(); r.u32(); T, N, nt, nn = {}, [], 0, 0
    while True:
        r.al(8); q0, tag = r.q, struct.unpack_from('<I', r.b, r.p)[0]
        if tag == 0: r.u32(); r.u64(nt); r.u64(nn); r.u64(); r.al(8); break
        # a dropped record is read with the writer off
        keep = r.o, r.q
        if tag == 2: skip = struct.unpack_from('<I', r.b, r.p + 12)[0] in drop_t
        else: skip = tag == 3 and len(N) in drop_n
        if skip: r.o = None
        r.u32()
        if tag == 1: r.str(); r.u32()
        elif tag == 2: r.u32(); r.u32(); i = r.u32(); T[i] = meta(r, change.get(i)); data(r); nt += not skip
        elif tag == 3:
            r.u32(); r.u32(); r.u32(); r.str(); r.str(); ty = r.str()
            for _ in range(r.u32()):
                pt = r.u32(); r.str()
                if pt == 0:
                    if r.u32() == 0x0608: r.str()
                    else: r.u64()
                else: ntensor(r, change)
            a = [ntensor(r, change) for _ in range(r.u32())]; b = [ntensor(r, change) for _ in range(r.u32())]; N.append((ty, a, b)); nn += not skip
        else: raise SystemExit(f'tag {tag} at {r.p}')
        if skip: r.o, r.q = keep
    return T, N, r
def integer_io(src_path, dst_path, copy=False):
    """Writes DST; returns the renamed (kind, tensor) list. Empty: every input and output is an integer already."""
    ch, dt, dn, names = {}, set(), set(), []
    with open(src_path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as src:
        T, N, _ = walk(src, None)
        if not copy:
            for k, (ty, i, o) in enumerate(N):
                if ty != b'Convert' or len(i) != 1 or len(o) != 1: continue
                (n0, t0, d0), (n1, t1, d1) = T[i[0]], T[o[0]]
                if t0 == WRITE and d0 == F32 and d1 == U16: ch[o[0]] = (WRITE, n0); dt.add(i[0]); dn.add(k); names.append(('input', n0.decode()))
                if t1 == READ and d1 == F32 and d0 == U16: ch[i[0]] = (READ, n1); dt.add(o[0]); dn.add(k); names.append(('output', n1.decode()))
            left = [n.decode() for i, (n, t, d) in T.items() if d == F32 and i not in dt and t in (WRITE, READ)]
            if left: raise ValueError('float32 inputs or outputs without a 16-bit integer behind them: ' + ', '.join(left))
            if any(dt & set(i + o) for k, (ty, i, o) in enumerate(N) if k not in dn): raise ValueError('a float32 input or output is used by more than its Convert')
        with open(dst_path, 'wb', 1 << 22) as g: walk(src, g, ch, dt, dn)
    return names
if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--copy']
    for kind, n in integer_io(a[0], a[1], '--copy' in sys.argv): print(kind, n)
