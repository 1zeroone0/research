"""The same work every time, so only the machine can change how long it takes. Prints seconds for each kind of work, and a hash of every result: if a hash
changes, it wasn't the same work."""
import hashlib, json, os, sys, time
import numpy as np
def python(): n = 0; [n := (n * 31 + i) % 1000003 for i in range(12_000_000)]; return n
def hashing(): b = bytes(range(256)) * 4096; h = hashlib.sha256(); [h.update(b) for _ in range(3000)]; return h.hexdigest()
def matrices(): a = np.random.default_rng(1).integers(0, 9, (1600, 1600)).astype('f8'); x = a; [x := (x @ a) % 9 for _ in range(12)]; return int(x.sum())
def memory(): a = np.arange(60_000_000, dtype='i8'); [np.add(a, i, out=a) for i in range(12)]; return int(a[-1])
def disk():
    b = os.urandom(1) * (1 << 20); h = hashlib.md5()
    with open('/work/big', 'wb') as f: [f.write(b) for _ in range(1500)]; f.flush(); os.fsync(f.fileno())
    os.remove('/work/big'); return 1500
took, made = {}, {}
for f in (python, hashing, matrices, memory, disk): t = time.perf_counter(); made[f.__name__] = str(f()); took[f.__name__] = round(time.perf_counter() - t, 3)
print('FIXED', json.dumps(dict(seconds=took, results=hashlib.sha256(json.dumps(made, sort_keys=True).encode()).hexdigest()[:16])))
