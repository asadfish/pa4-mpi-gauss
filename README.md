# PA4 MPI 高斯消去实验

## 编译
```bash
mpicxx mpi_gauss.cpp -O2 -fopenmp -pthread -o mpi_gauss
```

## 快速测试
```bash
mpirun -np 2 ./mpi_gauss 256 bcast-cyclic 1 1
```

## 参数说明
```bash
mpirun -np <进程数> ./mpi_gauss <矩阵规模N> <模式> <是否使用NEON> <每进程OpenMP线程数>
```

模式：
- `bcast-block`：阻塞 MPI_Bcast + 矩阵块划分
- `bcast-cyclic`：阻塞 MPI_Bcast + 矩阵循环行划分
- `ibcast-cyclic`：非阻塞 MPI_Ibcast + 矩阵循环行划分

## 一键运行
```bash
bash run_pa4.sh
```

输出中 `max_error=0.000000` 或接近 0 说明并行结果正确。
