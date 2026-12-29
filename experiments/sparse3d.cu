// CUDA source portability experiment. Same [voxel][offset][channel] gather
// order and zero sentinel as praecise-diffusion/src/sparse3d.rs. Keep the
// fixture small enough for a strict equality check on every output.
#include <cstdio>
#ifndef HOST_REFERENCE
#include <cuda_runtime.h>
#define CHECK(call) do { if ((call) != cudaSuccess) { \
    std::fprintf(stderr, "failed: %s\n", #call); return 1; } } while (0)
#define DEVICE __device__
#else
#define DEVICE
#endif

constexpr int N = 17, C = 32, M = 4;
DEVICE float project(int i, const int *ids, const float *x, const float *w) {
    const int row = i / M, out = i % M;
    float sum = 0;
    for (int d = 0; d < 27; ++d) {
        const int j = ids[row * 27 + d];
        if (j == N) continue;
        for (int c = 0; c < C; ++c)
            sum += x[j * C + c] * w[(out * 27 + d) * C + c];
    }
    return sum;
}

#ifndef HOST_REFERENCE
__global__ void sparse(const int *ids, const float *x, const float *w, float *y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N * M) y[i] = project(i, ids, x, w);
}
#endif

int main() {
    int ids[N * 27];
    float x[N * C], w[M * 27 * C] = {}, y[N * M] = {};
    for (int z = 0; z < N; ++z) {
        for (int d = 0; d < 27; ++d) {
            const int j = z + d - 13;
            ids[z * 27 + d] = d >= 12 && d <= 14 && j >= 0 && j < N ? j : N;
        }
        for (int c = 0; c < C; ++c) x[z * C + c] = float(z + c + 1);
    }
    for (int m = 0; m < M; ++m) {
        w[(m * 27 + 12) * C + m] = -1;
        w[(m * 27 + 13) * C + m] = 2;
        w[(m * 27 + 14) * C + m] = 3;
    }
#ifdef HOST_REFERENCE
    for (int i = 0; i < N * M; ++i) y[i] = project(i, ids, x, w);
    const char *path = "host reference";
#else
    int *di;
    float *dx, *dw, *dy;
    CHECK(cudaMalloc((void **)&di, sizeof(ids)));
    CHECK(cudaMalloc((void **)&dx, sizeof(x)));
    CHECK(cudaMalloc((void **)&dw, sizeof(w)));
    CHECK(cudaMalloc((void **)&dy, sizeof(y)));
    CHECK(cudaMemcpy(di, ids, sizeof(ids), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dw, w, sizeof(w), cudaMemcpyHostToDevice));
    sparse<<<(N * M + 63) / 64, 64>>>(di, dx, dw, dy);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(y, dy, sizeof(y), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(di));
    CHECK(cudaFree(dx));
    CHECK(cudaFree(dw));
    CHECK(cudaFree(dy));
    const char *path = "CUDA source";
#endif
    for (int i = 0; i < N * M; ++i) {
        const int z = i / M;
        const float v = float(z + i % M + 1);
        const float expected = 2*v - (z ? v-1 : 0) + (z+1 < N ? 3*(v+1) : 0);
        if (y[i] != expected) {
            std::fprintf(stderr, "%s: output %d got %g expected %g\n", path, i, y[i], expected);
            return 1;
        }
    }
    std::printf("%s: %d sparse outputs matched\n", path, N * M);
}
