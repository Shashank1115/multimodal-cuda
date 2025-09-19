// // kernels/matmul_tiled.cu
// // Simple tiled matmul kernel: C = A * B^T
// // A: Q x D ; B: N x D  (both row-major)
// // C: Q x N  (row-major)
// // NOTE: This is a reference kernel for PyCUDA/C++ integration and not required by the Numba path.

// __global__ void matmul_tiled(
//     const float* __restrict__ A,
//     const float* __restrict__ B,
//     float* __restrict__ C,
//     int Qn, int Nn, int Ddim)
// {
//     const int TILE_M = 16;
//     const int TILE_N = 16;
//     const int TILE_K = 16;

//     __shared__ float sA[TILE_M][TILE_K];
//     __shared__ float sB[TILE_N][TILE_K];

//     int blockRow = blockIdx.y;
//     int blockCol = blockIdx.x;

//     int row = blockRow * TILE_M + threadIdx.y;
//     int col = blockCol * TILE_N + threadIdx.x;

//     float acc = 0.0f;

//     for (int k0 = 0; k0 < Ddim; k0 += TILE_K) {
//         int a_col = k0 + threadIdx.x;
//         if (row < Qn && a_col < Ddim) {
//             sA[threadIdx.y][threadIdx.x] = A[row * Ddim + a_col];
//         } else {
//             sA[threadIdx.y][threadIdx.x] = 0.0f;
//         }

//         int b_col = k0 + threadIdx.y;
//         if (col < Nn && b_col < Ddim) {
//             // B is N x D; element (col, b_col)
//             sB[threadIdx.x][threadIdx.y] = B[col * Ddim + b_col];
//         } else {
//             sB[threadIdx.x][threadIdx.y] = 0.0f;
//         }

//         __syncthreads();

//         for (int kk = 0; kk < TILE_K; ++kk) {
//             acc += sA[threadIdx.y][kk] * sB[threadIdx.x][kk];
//         }

//         __syncthreads();
//     }

//     if (row < Qn && col < Nn) {
//         C[row * Nn + col] = acc;
//     }
// }
