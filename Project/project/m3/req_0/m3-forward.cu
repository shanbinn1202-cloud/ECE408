#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"

#define TILE_WIDTH 16
#define BLOCK_SIZE 16




__global__ void matrix_unrolling_kernel(const float *input, float *output,
                                        const int Batch, const int Channel,
                                        const int Height, const int Width,
                                        const int K) {
    /*
    Modify this function to implement the input matrix unrolling kernel.

    Function paramter definitions:
    input - input
    output - output
    Batch - batch_size (number of images in x)
    Channel - number of input feature maps
    Height - input height dimension
    Width - input width dimension
    K - kernel height and width (K x K)
    */
    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)

    #define in_4d(i3, i2, i1, i0) input[(i3) * (Channel * Height * Width) + (i2) * (Height * Width) + (i1) * (Width) + i0]

    // TODO: Insert your input matrix unrolling kernel code here
    size_t ckk = Channel*K*K;
    size_t bhw = Batch*Height_out*Width_out;
    size_t h_un = blockDim.y * blockIdx.y + threadIdx.y;
    size_t w_un = blockDim.x * blockIdx.x + threadIdx.x;
    if (h_un < ckk && w_un < bhw) {
        size_t c = h_un / (K * K);
        size_t p = (h_un % (K * K)) / K; 
        size_t q = (h_un % (K * K)) % K; 

        size_t b = w_un / (Height_out * Width_out); 
        size_t h = (w_un % (Height_out * Width_out)) / Width_out;
        size_t w = (w_un % (Height_out * Width_out)) % Width_out;

        size_t input_b = b;
        size_t input_c = c;
        size_t input_h = h + p;
        size_t input_w = w + q;

        float value = in_4d(input_b, input_c, input_h, input_w);
        size_t index = h_un * bhw + w_un;
        output[index] = value;
    }
    #undef in_4d
}

// Tiled matrix multiplication kernel. Computes C = AB
// You don't need to modify this kernel.
__global__ void matrixMultiplyShared(const float *A, const float *B, float *C,
                                     int numARows, int numAColumns,
                                     int numBRows, int numBColumns,
                                     int numCRows, int numCColumns)
{
    __shared__ float tileA[TILE_WIDTH][TILE_WIDTH];     
    __shared__ float tileB[TILE_WIDTH][TILE_WIDTH];

    int by = blockIdx.y, bx = blockIdx.x, ty = threadIdx.y, tx = threadIdx.x;

    int row = by * TILE_WIDTH + ty, col = bx * TILE_WIDTH + tx;
    float val = 0;

    for (int tileId = 0; tileId < (numAColumns - 1) / TILE_WIDTH + 1; tileId++) {
        if (row < numARows && tileId * TILE_WIDTH + tx < numAColumns) {
            tileA[ty][tx] = A[(size_t) row * numAColumns + tileId * TILE_WIDTH + tx];
        } else {
            tileA[ty][tx] = 0;
        }
        if (col < numBColumns && tileId * TILE_WIDTH + ty < numBRows) {
            tileB[ty][tx] = B[((size_t) tileId * TILE_WIDTH + ty) * numBColumns + col];
        } else {
            tileB[ty][tx] = 0;
        }
        __syncthreads();

        if (row < numCRows && col < numCColumns) {
            for (int i = 0; i < TILE_WIDTH; i++) {
                val += tileA[ty][i] * tileB[i][tx];
            }
        }
        __syncthreads();
    }

    if (row < numCRows && col < numCColumns) {
        C[row * numCColumns + col] = val;
    }
}

// Permutes the matmul result.
// The output feature map after matmul is of shape Map_out x Batch x Height_out x Width_out,
// and we need to permute it into Batch x Map_out x Height_out x Width_out.
// You don't need to modify this kernel.
__global__ void matrix_permute_kernel(const float *input, float *output, int Map_out,
                                      int Batch, int image_size) {
    int b = blockIdx.y;
    int x = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (x < image_size) {
        for (int m = 0; m < Map_out; m++) {
            output[b * Map_out * image_size + m * image_size + x] =
                    input[m * Batch * image_size + b * image_size + x];
        }
    }
}

__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;
    const int bhw = Batch * Height_out * Width_out;
    const int ckk = Channel * K * K;

    size_t input_size = Batch * Channel * Height * Width * sizeof(float);
    size_t output_size = Batch * Map_out * Height_out * Width_out * sizeof(float);
    size_t mask_size = Map_out * ckk * sizeof(float);

    cudaStream_t streams[8];
    for (int i = 0; i < 8; i++) {
        cudaStreamCreate(&streams[i]);
    }

    cudaMalloc((void**)device_input_ptr, input_size);
    cudaMalloc((void**)device_output_ptr, output_size);
    cudaMalloc((void**)device_mask_ptr, mask_size);

    float *unrolled_matrix[32], *matmul_output[32];
    int batch_per_stream = Batch / 32;
    int batch_remainder = Batch % 32;
    for (int i = 0; i < 32; i++) {
        int effective_batch = (i < 31) ? batch_per_stream : batch_per_stream + batch_remainder; 
        cudaMalloc((void**)&unrolled_matrix[i], (size_t)(ckk * effective_batch * Height_out * Width_out) * sizeof(float));
        cudaMalloc((void**)&matmul_output[i], (size_t)(Map_out * effective_batch * Height_out * Width_out) * sizeof(float));
    }

    cudaHostRegister((void*)host_input, input_size, cudaHostRegisterDefault);
    cudaHostRegister((void*)host_mask, mask_size, cudaHostRegisterDefault);
    cudaHostRegister((void*)host_output, output_size, cudaHostRegisterDefault);

    dim3 unroll_block(BLOCK_SIZE, BLOCK_SIZE);
    cudaMemcpyAsync(*device_mask_ptr, host_mask, mask_size, cudaMemcpyHostToDevice, streams[0]);
    cudaStreamSynchronize(streams[0]);

    int effective_batches[32];
    size_t offsets[32];
    int effective_batch;
    int offset;

    for (int i = 0; i < 32; i++) {
        effective_batches[i] = (i < 31) ? batch_per_stream : batch_per_stream + batch_remainder;
        offsets[i] = i * batch_per_stream * Channel * Height * Width * sizeof(float);
        effective_batch = effective_batches[i];
        offset = offsets[i];

        cudaMemcpyAsync((char*)*device_input_ptr + offset, (char*)host_input + offset, 
                        effective_batch * Channel * Height * Width * sizeof(float), cudaMemcpyHostToDevice, streams[i%8]);

        dim3 unroll_grid((Height_out * Width_out * effective_batch - 1) / BLOCK_SIZE + 1, (ckk - 1) / BLOCK_SIZE + 1);
        matrix_unrolling_kernel<<<unroll_grid, unroll_block, 0, streams[i%8]>>>(
            (float*)((char*)*device_input_ptr + offset), unrolled_matrix[i], effective_batch, Channel, Height, Width, K);

        matrixMultiplyShared<<<unroll_grid, unroll_block, 4096, streams[i%8]>>>(
            *device_mask_ptr, unrolled_matrix[i], matmul_output[i], Map_out, ckk, ckk, Height_out * Width_out * effective_batch, Map_out, Height_out * Width_out * effective_batch);

        dim3 permute_kernel_grid_dim((Height_out * Width_out - 1) / BLOCK_SIZE + 1, effective_batch, 1);
        matrix_permute_kernel<<<permute_kernel_grid_dim, BLOCK_SIZE, 0, streams[i%8]>>>(
            matmul_output[i], (float*)((char*)*device_output_ptr + i * batch_per_stream * Map_out * Height_out * Width_out * sizeof(float)), Map_out, effective_batch, Height_out * Width_out);

        cudaMemcpyAsync((char*)host_output + i * batch_per_stream * Map_out * Height_out * Width_out * sizeof(float),
                        (char*)*device_output_ptr + i * batch_per_stream * Map_out * Height_out * Width_out * sizeof(float),
                        effective_batch * Map_out * Height_out * Width_out * sizeof(float), cudaMemcpyDeviceToHost, streams[i%8]);
    }

    for (int i = 0; i < 8; i++) {
        cudaStreamSynchronize(streams[i]);
        cudaFree(unrolled_matrix[i]);
        cudaFree(matmul_output[i]);
        cudaStreamDestroy(streams[i]);
    }

    cudaFree(*device_input_ptr);
    cudaFree(*device_output_ptr);
    cudaFree(*device_mask_ptr);
}



__host__ void GPUInterface::conv_forward_gpu(float *device_output, const float *device_input, const float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{


}


__host__ void GPUInterface::conv_forward_gpu_epilog(float *host_output, float *device_output, float *device_input, float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{


}


__host__ void GPUInterface::get_device_properties()
{
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);

    for(int dev = 0; dev < deviceCount; dev++)
    {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, dev);

        std::cout<<"Device "<<dev<<" name: "<<deviceProp.name<<std::endl;
        std::cout<<"Computational capabilities: "<<deviceProp.major<<"."<<deviceProp.minor<<std::endl;
        std::cout<<"Max Global memory size: "<<deviceProp.totalGlobalMem<<std::endl;
        std::cout<<"Max Constant memory size: "<<deviceProp.totalConstMem<<std::endl;
        std::cout<<"Max Shared memory size per block: "<<deviceProp.sharedMemPerBlock<<std::endl;
        std::cout<<"Max threads per block: "<<deviceProp.maxThreadsPerBlock<<std::endl;
        std::cout<<"Max block dimensions: "<<deviceProp.maxThreadsDim[0]<<" x, "<<deviceProp.maxThreadsDim[1]<<" y, "<<deviceProp.maxThreadsDim[2]<<" z"<<std::endl;
        std::cout<<"Max grid dimensions: "<<deviceProp.maxGridSize[0]<<" x, "<<deviceProp.maxGridSize[1]<<" y, "<<deviceProp.maxGridSize[2]<<" z"<<std::endl;
        std::cout<<"Warp Size: "<<deviceProp.warpSize<<std::endl;
    }
}