#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define HAS_NEON 1
#else
#define HAS_NEON 0
#endif

using Matrix = std::vector<float>;

static inline double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(high_resolution_clock::now().time_since_epoch()).count();
}

static inline float& at(Matrix& A, int n, int i, int j) { return A[(size_t)i * n + j]; }

void init_matrix(Matrix& A, int n) {
    A.assign((size_t)n * n, 0.0f);
    for (int i = 0; i < n; ++i) {
        at(A, n, i, i) = 1.0f;
        for (int j = i + 1; j < n; ++j) at(A, n, i, j) = (float)((i * 13 + j * 7) % 10 + 1);
    }
    for (int i = 1; i < n; ++i) {
        float c = 0.01f * (float)((i % 5) + 1);
        for (int j = 0; j < n; ++j) at(A, n, i, j) += c * at(A, n, i - 1, j);
    }
}

double max_error(const Matrix& A, const Matrix& B) {
    double err = 0.0;
    for (size_t i = 0; i < A.size(); ++i) err = std::max(err, std::fabs((double)A[i] - (double)B[i]));
    return err;
}

static inline void div_row_scalar(float* row, int start, int n, float pivot) {
    for (int j = start; j < n; ++j) row[j] /= pivot;
}

static inline void elim_row_scalar(float* row_i, const float* row_k, int start, int n, float factor) {
    for (int j = start; j < n; ++j) row_i[j] -= factor * row_k[j];
}

static inline void div_row_neon(float* row, int start, int n, float pivot) {
#if HAS_NEON
    int j = start;
    float32x4_t pivot_v = vdupq_n_f32(pivot);
    for (; j + 4 <= n; j += 4) {
        float32x4_t x = vld1q_f32(row + j);
        x = vdivq_f32(x, pivot_v);
        vst1q_f32(row + j, x);
    }
    for (; j < n; ++j) row[j] /= pivot;
#else
    div_row_scalar(row, start, n, pivot);
#endif
}

static inline void elim_row_neon(float* row_i, const float* row_k, int start, int n, float factor) {
#if HAS_NEON
    int j = start;
    float32x4_t factor_v = vdupq_n_f32(factor);
    for (; j + 4 <= n; j += 4) {
        float32x4_t vi = vld1q_f32(row_i + j);
        float32x4_t vk = vld1q_f32(row_k + j);
        vi = vmlsq_f32(vi, factor_v, vk);
        vst1q_f32(row_i + j, vi);
    }
    for (; j < n; ++j) row_i[j] -= factor * row_k[j];
#else
    elim_row_scalar(row_i, row_k, start, n, factor);
#endif
}

void gauss_serial(Matrix& A, int n, bool use_neon) {
    for (int k = 0; k < n; ++k) {
        float* row_k = &A[(size_t)k * n];
        float pivot = row_k[k];
        if (use_neon) div_row_neon(row_k, k + 1, n, pivot);
        else div_row_scalar(row_k, k + 1, n, pivot);
        row_k[k] = 1.0f;
        for (int i = k + 1; i < n; ++i) {
            float* row_i = &A[(size_t)i * n];
            float factor = row_i[k];
            if (use_neon) elim_row_neon(row_i, row_k, k + 1, n, factor);
            else elim_row_scalar(row_i, row_k, k + 1, n, factor);
            row_i[k] = 0.0f;
        }
    }
}

static inline bool owner_block(int row, int rank, int size, int n) {
    int base = n / size, rem = n % size;
    int start = rank * base + std::min(rank, rem);
    int cnt = base + (rank < rem ? 1 : 0);
    return row >= start && row < start + cnt;
}

static inline int owner_of_row_block(int row, int size, int n) {
    int base = n / size, rem = n % size;
    int border = (base + 1) * rem;
    if (row < border) return row / (base + 1);
    return rem + (row - border) / base;
}

static inline bool owner_cyclic(int row, int rank, int size) { return row % size == rank; }
static inline int owner_of_row_cyclic(int row, int size) { return row % size; }

void gather_matrix_to_root(const Matrix& local_A, Matrix& full_A, int n, int rank, int size, const std::string& dist) {
    if (rank == 0) {
        full_A.assign((size_t)n * n, 0.0f);
        for (int i = 0; i < n; ++i) {
            bool mine = (dist == "block") ? owner_block(i, rank, size, n) : owner_cyclic(i, rank, size);
            if (mine) std::memcpy(&full_A[(size_t)i * n], &local_A[(size_t)i * n], sizeof(float) * n);
        }
        for (int src = 1; src < size; ++src) {
            for (int i = 0; i < n; ++i) {
                bool src_has = (dist == "block") ? owner_block(i, src, size, n) : owner_cyclic(i, src, size);
                if (src_has) MPI_Recv(&full_A[(size_t)i * n], n, MPI_FLOAT, src, i, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        }
    } else {
        for (int i = 0; i < n; ++i) {
            bool mine = (dist == "block") ? owner_block(i, rank, size, n) : owner_cyclic(i, rank, size);
            if (mine) MPI_Send((void*)&local_A[(size_t)i * n], n, MPI_FLOAT, 0, i, MPI_COMM_WORLD);
        }
    }
}

double gauss_mpi(Matrix& local_A, int n, int rank, int size, const std::string& mode, bool use_neon, int omp_threads) {
    std::vector<float> pivot_row(n, 0.0f);
    bool is_block = (mode == "bcast-block");
    bool use_ibcast = (mode == "ibcast-cyclic");
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    omp_set_num_threads(omp_threads);
    for (int k = 0; k < n; ++k) {
        int root = is_block ? owner_of_row_block(k, size, n) : owner_of_row_cyclic(k, size);
        bool mine_k = is_block ? owner_block(k, rank, size, n) : owner_cyclic(k, rank, size);
        if (mine_k) {
            float* row_k = &local_A[(size_t)k * n];
            float pivot = row_k[k];
            if (use_neon) div_row_neon(row_k, k + 1, n, pivot);
            else div_row_scalar(row_k, k + 1, n, pivot);
            row_k[k] = 1.0f;
            std::memcpy(pivot_row.data(), row_k, sizeof(float) * n);
        }
        if (use_ibcast) {
            MPI_Request req;
            MPI_Ibcast(pivot_row.data(), n, MPI_FLOAT, root, MPI_COMM_WORLD, &req);
            MPI_Wait(&req, MPI_STATUS_IGNORE);
        } else {
            MPI_Bcast(pivot_row.data(), n, MPI_FLOAT, root, MPI_COMM_WORLD);
        }
#pragma omp parallel for schedule(static)
        for (int i = k + 1; i < n; ++i) {
            bool mine_i = is_block ? owner_block(i, rank, size, n) : owner_cyclic(i, rank, size);
            if (!mine_i) continue;
            float* row_i = &local_A[(size_t)i * n];
            float factor = row_i[k];
            if (use_neon) elim_row_neon(row_i, pivot_row.data(), k + 1, n, factor);
            else elim_row_scalar(row_i, pivot_row.data(), k + 1, n, factor);
            row_i[k] = 0.0f;
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    return (t1 - t0) * 1e6;
}

void usage(int rank) {
    if (rank == 0) {
        std::cerr << "Usage:\n  mpirun -np <p> ./mpi_gauss <N> <mode> <neon 0/1> <omp_threads>\n"
                  << "Modes: bcast-block, bcast-cyclic, ibcast-cyclic\n";
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc < 5) {
        usage(rank);
        MPI_Finalize();
        return 1;
    }
    int n = std::atoi(argv[1]);
    std::string mode = argv[2];
    bool use_neon = std::atoi(argv[3]) != 0;
    int omp_threads = std::atoi(argv[4]);
    if (!(mode == "bcast-block" || mode == "bcast-cyclic" || mode == "ibcast-cyclic")) {
        usage(rank);
        MPI_Finalize();
        return 1;
    }
    Matrix base, serial;
    double serial_us = 0.0;
    if (rank == 0) {
        init_matrix(base, n);
        serial = base;
        double s0 = now_us();
        gauss_serial(serial, n, use_neon);
        double s1 = now_us();
        serial_us = s1 - s0;
    }
    MPI_Bcast(&serial_us, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    Matrix local_A((size_t)n * n, 0.0f);
    if (rank == 0) local_A = base;
    MPI_Bcast(local_A.data(), n * n, MPI_FLOAT, 0, MPI_COMM_WORLD);
    double mpi_us = gauss_mpi(local_A, n, rank, size, mode, use_neon, omp_threads);
    Matrix gathered;
    gather_matrix_to_root(local_A, gathered, n, rank, size, mode == "bcast-block" ? "block" : "cyclic");
    if (rank == 0) {
        double err = max_error(serial, gathered);
        std::cout << "N=" << n
                  << ", mode=" << mode
                  << ", proc=" << size
                  << ", omp_threads=" << omp_threads
                  << ", neon=" << use_neon
                  << ", HAS_NEON=" << HAS_NEON
                  << ", serial_us=" << std::fixed << std::setprecision(3) << serial_us
                  << ", mpi_us=" << mpi_us
                  << ", speedup=" << serial_us / mpi_us
                  << ", max_error=" << err << std::endl;
    }
    MPI_Finalize();
    return 0;
}
