"""Запускает все 4 версии на разных тестах и числе потоков/процессов.
Проверяет: 1) совпадение с прямым решением, 2) совпадение версий между собой."""
import os
import subprocess
import sys
import tempfile
import numpy as np

MPIRUN = os.environ.get("MPIRUN", "mpirun --oversubscribe").split()
ENV = dict(os.environ, OMP_NUM_THREADS="1")


def exact(t, x, y):
    return [np.sin(np.pi * x) * np.sin(np.pi * y), x * x - y * y,
            x * (1 - x) * y * (1 - y)][t]


def reference(n, t):
    h = 1 / (n + 1)
    s = np.arange(1, n + 1) * h
    x, y = np.meshgrid(s, s, indexing="ij")
    f = [2 * np.pi ** 2 * np.sin(np.pi * x) * np.sin(np.pi * y), 0 * x,
         2 * (x * (1 - x) + y * (1 - y))][t]
    D = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    A = np.kron(D, np.eye(n)) + np.kron(np.eye(n), D)
    b = h * h * f
    b[0] += exact(t, 0.0, s)
    b[-1] += exact(t, 1.0, s)
    b[:, 0] += exact(t, s, 0.0)
    b[:, -1] += exact(t, s, 1.0)
    return np.linalg.solve(A, b.ravel()).reshape(n, n)


def command(impl, p):
    if impl in ("pthreads", "omp"):
        return [f"./sor_{impl}", "-p", str(p)]
    prog = ["./sor_mpi"] if impl == "mpi_c" else [sys.executable, "src/sor_mpi.py"]
    return MPIRUN + ["-n", str(p)] + prog


failed = total = 0
with tempfile.TemporaryDirectory() as tmp:
    out = os.path.join(tmp, "sol.txt")
    for n in (1, 3, 16, 31):
        for t in (0, 1, 2):
            ref, first = reference(n, t), None
            for impl in ("pthreads", "omp", "mpi_c", "mpi_py"):
                for p in (1, 2, 5):
                    total += 1
                    if os.path.exists(out):
                        os.remove(out)
                    cmd = command(impl, p) + ["-n", str(n), "-t", str(t), "-e", "1e-12", "-o", out]
                    try:
                        subprocess.run(cmd, check=True, capture_output=True, timeout=60, env=ENV)
                        sol = np.loadtxt(out, ndmin=2)
                        first = sol if first is None else first
                        ok = (np.abs(sol - ref).max() < 1e-8
                              and np.abs(sol - first).max() < 1e-12)
                    except Exception as ex:
                        ok = False
                        print(ex)
                    if not ok:
                        failed += 1
                        print("FAIL", impl, "n", n, "test", t, "p", p)
print(f"{total - failed}/{total} passed")
sys.exit(1 if failed else 0)
