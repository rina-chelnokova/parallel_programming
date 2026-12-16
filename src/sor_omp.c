/* OpenMP: строки каждого цвета раздаются потокам через parallel for */
#include <omp.h>
#include "sor.h"

int main(int argc, char **argv) {
    Params p = parse(argc, argv);
    size_t size = (size_t)(p.n + 2) * (p.n + 2);
    double *u = malloc(size * sizeof *u), *b = malloc(size * sizeof *b);
    if (!u || !b) return 1;
    init_block(&p, 0, p.n, u, b);
    omp_set_num_threads(p.threads);

    double t = omp_get_wtime();
    int it = 0;
    double diff = p.eps + 1;
    while (it < p.maxit && diff >= p.eps) {
        diff = 0.0;
        #pragma omp parallel
        for (int color = 0; color < 2; color++) {
            /* в конце цикла потоки ждут друг друга */
            #pragma omp for schedule(static) reduction(max:diff)
            for (int i = 1; i <= p.n; i++) {
                double d = sweep(&p, u, b, 0, i, i, color);
                if (d > diff) diff = d;
            }
        }
        it++;
    }
    t = omp_get_wtime() - t;

    report("omp", &p, p.threads, it, t, max_error(&p, u, 0, p.n));
    if (p.out) {
        FILE *f = fopen(p.out, "w");
        if (!f) return 1;
        save_rows(f, &p, u, p.n);
        fclose(f);
    }
    free(u); free(b);
    return 0;
}
