import argparse
import numpy as np
from mpi4py import MPI


def exact(test, x, y):
    if test == 0:
        return np.sin(np.pi * x) * np.sin(np.pi * y)
    if test == 1:
        return x * x - y * y
    return x * (1 - x) * y * (1 - y)


def rhs(test, x, y):
    if test == 0:
        return 2 * np.pi * np.pi * np.sin(np.pi * x) * np.sin(np.pi * y)
    if test == 1:
        return np.zeros(np.broadcast(x, y).shape)
    return 2 * (x * (1 - x) + y * (1 - y))


def split(n, parts, k):
    base, rest = divmod(n, parts)
    return k * base + min(k, rest), base + (k < rest)


def sweep(u, b, w, first, color):
    """Обновляет точки одного цвета, возвращает наибольшее изменение."""
    diff = 0.0
    rows = u.shape[0] - 2
    n = u.shape[1] - 2
    for parity in (0, 1):  # нечётные и чётные локальные строки
        i0 = 1 + parity
        j0 = 1 + (first + i0 + 1 + color) % 2
        if i0 > rows or j0 > n:
            continue
        c = u[i0:rows + 1:2, j0:n + 1:2]
        avg = 0.25 * (u[i0 - 1:rows:2, j0:n + 1:2] + u[i0 + 1:rows + 2:2, j0:n + 1:2]
                      + u[i0:rows + 1:2, j0 - 1:n:2] + u[i0:rows + 1:2, j0 + 1:n + 2:2]
                      + b[i0:rows + 1:2, j0:n + 1:2])
        new = (1.0 - w) * c + w * avg
        diff = max(diff, float(np.abs(new - c).max()))
        c[...] = new
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("-t", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("-e", type=float, default=1e-10)
    ap.add_argument("-w", type=float, default=0.0)
    ap.add_argument("-k", type=int, default=100000)
    ap.add_argument("-o")
    a = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank, np_ = comm.Get_rank(), comm.Get_size()
    n, h = a.n, 1.0 / (a.n + 1)
    w = a.w if a.w > 0 else 2.0 / (1.0 + np.sin(np.pi * h))
    first, rows = split(n, np_, rank)

    gi = np.arange(first, first + rows + 2)
    x = (gi * h)[:, None]
    y = (np.arange(n + 2) * h)[None, :]
    u = np.zeros((rows + 2, n + 2))
    b = h * h * rhs(a.t, x, y)
    full = exact(a.t, x, y)
    u[:, 0], u[:, -1] = full[:, 0], full[:, -1]
    if first == 0:
        u[0] = full[0]
    if first + rows + 1 == n + 1:
        u[-1] = full[-1]

    up = rank - 1 if rank > 0 and rows > 0 else MPI.PROC_NULL
    down = rank + 1 if rows > 0 and first + rows < n else MPI.PROC_NULL

    comm.Barrier()
    t = MPI.Wtime()
    it, diff = 0, a.e + 1
    local, glob = np.zeros(1), np.zeros(1)
    while it < a.k and diff >= a.e:
        local[0] = 0.0
        for color in (0, 1):
            local[0] = max(local[0], sweep(u, b, w, first, color))
            comm.Sendrecv(u[1], dest=up, sendtag=0, recvbuf=u[rows + 1], source=down, recvtag=0)
            comm.Sendrecv(u[rows], dest=down, sendtag=1, recvbuf=u[0], source=up, recvtag=1)
        comm.Allreduce(local, glob, op=MPI.MAX)
        diff = glob[0]
        it += 1
    t = MPI.Wtime() - t

    inner = u[1:rows + 1, 1:n + 1]
    e = float(np.abs(inner - full[1:rows + 1, 1:n + 1]).max()) if rows else 0.0
    err = comm.reduce(e, op=MPI.MAX, root=0)
    if rank == 0:
        print(f"impl=mpi_py n={n} test={a.t} p={np_} iters={it} time={t:.6f} error={err:.6e}")
    if a.o:
        parts = comm.gather(inner, root=0)
        if rank == 0:
            np.savetxt(a.o, np.vstack(parts), fmt="%.17g")


if __name__ == "__main__":
    main()
