CC = gcc
MPICC = mpicc
CFLAGS = -O3 -std=c11 -Wall -Wextra -ffp-contract=off -D_POSIX_C_SOURCE=200809L

all: sor_pthreads sor_omp sor_mpi

sor_pthreads: src/sor_pthreads.c src/sor.h
	$(CC) $(CFLAGS) -pthread $< -o $@ -lm
sor_omp: src/sor_omp.c src/sor.h
	$(CC) $(CFLAGS) -fopenmp $< -o $@ -lm
sor_mpi: src/sor_mpi.c src/sor.h
	$(MPICC) $(CFLAGS) $< -o $@ -lm

test: all
	python3 tests/run_tests.py

clean:
	rm -f sor_pthreads sor_omp sor_mpi
