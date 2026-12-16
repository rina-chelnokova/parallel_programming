/* pthreads: у каждого потока своя полоса строк, синхронизация барьером */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <time.h>
#include "sor.h"

static Params p;
static double *u, *b;
static double (*diffs)[2]; /* максимум изменения каждого потока (чётная/нечётная итерация) */
static pthread_barrier_t bar;
static int iters;

static void *worker(void *arg) {
    int id = (int)(size_t)arg, first, rows, it = 0;
    split(p.n, p.threads, id, &first, &rows);
    double diff = p.eps + 1;
    while (it < p.maxit && diff >= p.eps) {
        double red = sweep(&p, u, b, 0, first + 1, first + rows, 0);
        pthread_barrier_wait(&bar); /* все красные готовы */
        double black = sweep(&p, u, b, 0, first + 1, first + rows, 1);
        int s = it % 2;
        diffs[id][s] = red > black ? red : black;
        pthread_barrier_wait(&bar); /* все чёрные и diffs готовы */
        diff = 0.0;
        for (int k = 0; k < p.threads; k++)
            if (diffs[k][s] > diff) diff = diffs[k][s];
        it++;
    }
    if (id == 0) iters = it;
    return NULL;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char **argv) {
    p = parse(argc, argv);
    size_t size = (size_t)(p.n + 2) * (p.n + 2);
    u = malloc(size * sizeof *u);
    b = malloc(size * sizeof *b);
    diffs = calloc(p.threads, sizeof *diffs);
    pthread_t *th = malloc(p.threads * sizeof *th);
    if (!u || !b || !diffs || !th) return 1;
    init_block(&p, 0, p.n, u, b);
    pthread_barrier_init(&bar, NULL, p.threads);

    double t = now();
    for (int i = 0; i < p.threads; i++)
        if (pthread_create(&th[i], NULL, worker, (void *)(size_t)i)) return 1;
    for (int i = 0; i < p.threads; i++) pthread_join(th[i], NULL);
    t = now() - t;

    report("pthreads", &p, p.threads, iters, t, max_error(&p, u, 0, p.n));
    if (p.out) {
        FILE *f = fopen(p.out, "w");
        if (!f) return 1;
        save_rows(f, &p, u, p.n);
        fclose(f);
    }
    pthread_barrier_destroy(&bar);
    free(u); free(b); free(diffs); free(th);
    return 0;
}
