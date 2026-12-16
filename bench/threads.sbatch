#!/bin/bash
#SBATCH --job-name=sor_threads
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -p tornado
#SBATCH --exclusive
#SBATCH --cpus-per-task=28
#SBATCH --time=01:00:00
#SBATCH --output=threads_%j.log
# Запуск из корня проекта: sbatch bench/threads.sbatch
# Имя раздела (#SBATCH -p ...) и модули зависят от вашего кластера.
module load compiler/gcc/11 mpi/openmpi/4.1.6/gcc/11 python/3.11
make sor_pthreads sor_omp
export OMP_PROC_BIND=close OMP_PLACES=cores
for p in 1 2 4 8 16 24 32 48; do
  for impl in pthreads omp; do
    for rep in 1 2 3; do
      ./sor_$impl -n 2000 -e 0 -k 500 -p $p
    done
  done
done
