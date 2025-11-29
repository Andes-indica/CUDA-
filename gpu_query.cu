#include <stdio.h>
#include <cuda_runtime.h>

int main() {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    printf("Number of CUDA Devices: %d\n", deviceCount);

    for (int dev = 0; dev < deviceCount; ++dev) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, dev);

        printf("\n=== GPU Device %d Information ===\n", dev);
        printf("Device name: %s\n", prop.name);
        printf("Compute capability: %d.%d\n", prop.major, prop.minor);
        printf("Total global memory: %zu bytes (%.2f GB)\n", prop.totalGlobalMem, prop.totalGlobalMem / (1024.0 * 1024 * 1024));
        printf("Shared memory per block: %zu bytes\n", prop.sharedMemPerBlock);
        printf("Constant memory: %zu bytes\n", prop.totalConstMem);
        printf("Max threads per block: %d\n", prop.maxThreadsPerBlock);
        printf("Max block dimensions: (%d, %d, %d)\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
        printf("Max grid dimensions: (%d, %d, %d)\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
        printf("Warp size: %d\n", prop.warpSize);
        printf("Clock rate: %.2f MHz\n", prop.clockRate / 1000.0);
        printf("Multiprocessor count: %d\n", prop.multiProcessorCount);
        printf("Concurrent kernels: %s\n", prop.concurrentKernels ? "Yes" : "No");
        printf("ECC enabled: %s\n", prop.ECCEnabled ? "Yes" : "No");
        printf("Double precision support: %s\n", (prop.major >= 2) ? "Yes" : "Limited or Full" );
    }
    return 0;
}
