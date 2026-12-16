#!/bin/bash
#SBATCH --job-name=sor_mpi
#SBATCH -p tornado
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=28
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=mpi_%j.log
# Запуск из корня проекта: sbatch bench/mpi.sbatch
# Нужны модули MPI и Python с numpy и mpi4py. Вместо mpirun может требоваться srun.
module load compiler/gcc/11 mpi/openmpi/4.1.6/gcc/11 python/3.11
make sor_mpi
export OMP_NUM_THREADS=1
for p in 1 2 4 8 16 32 48 64 96 112; do
  for rep in 1 2 3; do
    mpirun -n $p ./sor_mpi -n 2000 -e 0 -k 500
    mpirun -n $p python3 src/sor_mpi.py -n 2000 -e 0 -k 500
  done
done
