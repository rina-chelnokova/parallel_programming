# Эталон: та же разностная схема, но система решается напрямую, без релаксации.
# Запуск из папки проекта:  Rscript tests/reference.R
# В RStudio: установить рабочей папкой корень проекта и нажать Source.

exact <- function(t, x, y) switch(t + 1,
  sin(pi * x) * sin(pi * y), x^2 - y^2, x * (1 - x) * y * (1 - y))
rhs <- function(t, x, y) switch(t + 1,
  2 * pi^2 * sin(pi * x) * sin(pi * y), 0 * x, 2 * (x * (1 - x) + y * (1 - y)))

solve_ref <- function(n, t) {
  h <- 1 / (n + 1)
  s <- (1:n) * h
  x <- matrix(s, n, n)            # x меняется по строкам
  y <- t(x)                       # y меняется по столбцам
  D <- 2 * diag(n)
  D[abs(row(D) - col(D)) == 1] <- -1
  A <- kronecker(diag(n), D) + kronecker(D, diag(n))
  b <- h^2 * rhs(t, x, y)
  b[1, ] <- b[1, ] + exact(t, 0, s)
  b[n, ] <- b[n, ] + exact(t, 1, s)
  b[, 1] <- b[, 1] + exact(t, s, 0)
  b[, n] <- b[, n] + exact(t, s, 1)
  matrix(as.vector(solve(A, as.vector(b))), n, n)
}

# Сравнение с решением программы, если файл уже посчитан
n <- 50
for (t in 0:2) {
  ref <- solve_ref(n, t)
  write.table(format(ref, digits = 17), sprintf("ref_t%d.txt", t),
              quote = FALSE, row.names = FALSE, col.names = FALSE)
  file <- sprintf("sol_t%d.txt", t)
  if (file.exists(file)) {
    sol <- as.matrix(read.table(file))
    d <- max(abs(sol - ref))
    cat(sprintf("test %d: max |C - R| = %.3e  %s\n", t, d, if (d < 1e-7) "OK" else "FAIL"))
  } else {
    cat(sprintf("test %d: нет %s, сначала: ./sor_omp -n %d -t %d -o %s\n", t, file, n, t, file))
  }
}
