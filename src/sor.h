/* Общая часть всех C-версий.
 * Задача: -(u_xx + u_yy) = f на квадрате [0,1]x[0,1], значения на краях заданы.
 * Сетка n x n внутренних точек, вокруг неё рамка из граничных значений. */
#ifndef SOR_H
#define SOR_H
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define PI 3.14159265358979323846

typedef struct {
    int n, test, maxit, threads;
    double eps, w, h;
    const char *out;
} Params;

/* Три теста с известным точным решением */
static double exact(int test, double x, double y) {
    if (test == 0) return sin(PI * x) * sin(PI * y);
    if (test == 1) return x * x - y * y;
    return x * (1 - x) * y * (1 - y);
}
static double rhs(int test, double x, double y) {
    if (test == 0) return 2 * PI * PI * sin(PI * x) * sin(PI * y);
    if (test == 1) return 0.0;
    return 2 * (x * (1 - x) + y * (1 - y));
}

static Params parse(int argc, char **argv) {
    Params p = {100, 0, 100000, 1, 1e-10, 0.0, 0.0, NULL};
    int c;
    while ((c = getopt(argc, argv, "n:t:e:w:k:p:o:")) != -1) {
        switch (c) {
        case 'n': p.n = atoi(optarg); break;       /* размер сетки */
        case 't': p.test = atoi(optarg); break;    /* номер теста 0..2 */
        case 'e': p.eps = atof(optarg); break;     /* точность остановки */
        case 'w': p.w = atof(optarg); break;       /* параметр релаксации */
        case 'k': p.maxit = atoi(optarg); break;   /* максимум итераций */
        case 'p': p.threads = atoi(optarg); break; /* число потоков */
        case 'o': p.out = optarg; break;           /* файл для решения */
        default: exit(1);
        }
    }
    if (p.n < 1 || p.threads < 1 || p.test < 0 || p.test > 2) {
        fprintf(stderr, "bad arguments\n");
        exit(1);
    }
    p.h = 1.0 / (p.n + 1);
    if (p.w <= 0) p.w = 2.0 / (1.0 + sin(PI * p.h)); /* оптимальное w */
    return p;
}

/* Заполняет полосу: строки first..first+rows-1 общей сетки плюс по строке сверху и снизу.
 * u - решение (внутри нули, на краях граничные значения), b = h^2 * f. */
static void init_block(const Params *p, int first, int rows, double *u, double *b) {
    int m = p->n + 2;
    for (int i = 0; i <= rows + 1; i++) {
        int gi = first + i; /* номер строки в общей сетке, 0..n+1 */
        for (int j = 0; j < m; j++) {
            double x = gi * p->h, y = j * p->h;
            int edge = gi == 0 || gi == p->n + 1 || j == 0 || j == p->n + 1;
            u[(size_t)i * m + j] = edge ? exact(p->test, x, y) : 0.0;
            b[(size_t)i * m + j] = p->h * p->h * rhs(p->test, x, y);
        }
    }
}

/* Обновляет точки одного цвета в строках lo..hi (локальные номера).
 * Возвращает наибольшее изменение. */
static double sweep(const Params *p, double *u, const double *b,
                    int first, int lo, int hi, int color) {
    int m = p->n + 2;
    double diff = 0.0, w = p->w;
    for (int i = lo; i <= hi; i++) {
        double *r = u + (size_t)i * m;
        const double *f = b + (size_t)i * m;
        for (int j = 1 + (first + i + 1 + color) % 2; j <= p->n; j += 2) {
            double avg = 0.25 * (r[j - m] + r[j + m] + r[j - 1] + r[j + 1] + f[j]);
            double v = (1.0 - w) * r[j] + w * avg;
            double d = fabs(v - r[j]);
            if (d > diff) diff = d;
            r[j] = v;
        }
    }
    return diff;
}

/* Делит n строк на parts частей */
static inline void split(int n, int parts, int k, int *first, int *rows) {
    *rows = n / parts + (k < n % parts);
    *first = k * (n / parts) + (k < n % parts ? k : n % parts);
}

static double max_error(const Params *p, const double *u, int first, int rows) {
    int m = p->n + 2;
    double e = 0.0;
    for (int i = 1; i <= rows; i++)
        for (int j = 1; j <= p->n; j++) {
            double d = fabs(u[(size_t)i * m + j] -
                            exact(p->test, (first + i) * p->h, j * p->h));
            if (d > e) e = d;
        }
    return e;
}

/* Пишет внутренние точки: строки 1..rows */
static void save_rows(FILE *f, const Params *p, const double *u, int rows) {
    int m = p->n + 2;
    for (int i = 1; i <= rows; i++)
        for (int j = 1; j <= p->n; j++)
            fprintf(f, "%.17g%c", u[(size_t)i * m + j], j == p->n ? '\n' : ' ');
}

static void report(const char *name, const Params *p, int np, int it, double t, double err) {
    printf("impl=%s n=%d test=%d p=%d iters=%d time=%.6f error=%.6e\n",
           name, p->n, p->test, np, it, t, err);
}
#endif
