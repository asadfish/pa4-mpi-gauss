#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
MPICXX=${MPICXX:-mpicxx}
MPIRUN=${MPIRUN:-mpirun}
echo "== Environment =="
date
hostname
echo "MPICXX=$MPICXX"
echo "MPIRUN=$MPIRUN"
echo "== Build =="
$MPICXX mpi_gauss.cpp -O2 -fopenmp -pthread -o mpi_gauss
echo "== Quick correctness test =="
$MPIRUN -np 2 ./mpi_gauss 256 bcast-cyclic 1 1 | tee result_quick.txt
echo "== Basic experiment: different process counts and distributions =="
: > result_basic.txt
for n in 512 1024 1500; do
  for p in 1 2 4; do
    for mode in bcast-block bcast-cyclic; do
      echo "----- n=$n p=$p mode=$mode -----" | tee -a result_basic.txt
      $MPIRUN -np $p ./mpi_gauss $n $mode 1 1 | tee -a result_basic.txt
    done
  done
done
echo "== Advanced experiment 1: blocking Bcast vs nonblocking Ibcast =="
: > result_ibcast.txt
for n in 512 1024 1500; do
  for p in 2 4; do
    for mode in bcast-cyclic ibcast-cyclic; do
      echo "----- n=$n p=$p mode=$mode -----" | tee -a result_ibcast.txt
      $MPIRUN -np $p ./mpi_gauss $n $mode 1 1 | tee -a result_ibcast.txt
    done
  done
done
echo "== Advanced experiment 2: hybrid MPI + OpenMP + NEON =="
: > result_hybrid.txt
for n in 1024 1500; do
  for p in 2 4; do
    for t in 1 2 4; do
      echo "----- n=$n p=$p omp_threads=$t -----" | tee -a result_hybrid.txt
      $MPIRUN -np $p ./mpi_gauss $n bcast-cyclic 1 $t | tee -a result_hybrid.txt
    done
  done
done
echo "All done."
