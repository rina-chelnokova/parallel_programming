/* MPI: каждый процесс хранит свою полосу строк и обменивается крайними строками с соседями */
#include <mpi.h>
#include "sor.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, np, first, rows;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    Params p = parse(argc, argv);
    split(p.n, np, rank, &first, &rows);

    int m = p.n + 2;
    size_t size = (size_t)(rows + 2) * m;
    double *u = malloc(size * sizeof *u), *b = malloc(size * sizeof *b);
    if (!u || !b) MPI_Abort(MPI_COMM_WORLD, 1);
    init_block(&p, first, rows, u, b);

    /* если процессов больше, чем строк, лишние ни с кем не обмениваются */
    int up = (rank > 0 && rows > 0) ? rank - 1 : MPI_PROC_NULL;
    int down = (rows > 0 && first + rows < p.n) ? rank + 1 : MPI_PROC_NULL;

    MPI_Barrier(MPI_COMM_WORLD);
    double t = MPI_Wtime();
    int it = 0;
    double diff = p.eps + 1;
    while (it < p.maxit && diff >= p.eps) {
        double local = 0.0;
        for (int color = 0; color < 2; color++) {
            double d = sweep(&p, u, b, first, 1, rows, color);
            if (d > local) local = d;
            /* свою первую строку вверх, получаем строку снизу */
            MPI_Sendrecv(u + m, m, MPI_DOUBLE, up, 0,
                         u + (size_t)(rows + 1) * m, m, MPI_DOUBLE, down, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            /* свою последнюю строку вниз, получаем строку сверху */
            MPI_Sendrecv(u + (size_t)rows * m, m, MPI_DOUBLE, down, 1,
                         u, m, MPI_DOUBLE, up, 1,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        MPI_Allreduce(&local, &diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        it++;
    }
    t = MPI_Wtime() - t;

    double e = max_error(&p, u, first, rows), err;
    MPI_Reduce(&e, &err, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) report("mpi_c", &p, np, it, t, err);

    if (p.out) { /* процесс 0 пишет свою полосу, затем принимает остальные по очереди */
        if (rank == 0) {
            FILE *f = fopen(p.out, "w");
            if (!f) MPI_Abort(MPI_COMM_WORLD, 1);
            save_rows(f, &p, u, rows);
            for (int k = 1; k < np; k++) {
                int kf, kr;
                split(p.n, np, k, &kf, &kr);
                if (kr == 0) continue;
                double *tmp = malloc((size_t)(kr + 2) * m * sizeof *tmp);
                MPI_Recv(tmp + m, kr * m, MPI_DOUBLE, k, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                save_rows(f, &p, tmp, kr);
                free(tmp);
            }
            fclose(f);
        } else if (rows > 0) {
            MPI_Send(u + m, rows * m, MPI_DOUBLE, 0, 2, MPI_COMM_WORLD);
        }
    }
    free(u); free(b);
    MPI_Finalize();
    return 0;
}
