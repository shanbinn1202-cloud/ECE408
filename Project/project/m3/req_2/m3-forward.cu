#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"

#define TILE_WIDTH 16
#define BLOCK_SIZE 16

// Tiled matrix multiplication kernel. Computes C = AB
// You don't need to modify this kernel.
__global__ void conv_kernel(const float *mask, const float *input, float *output,
                                     int Map_out,int Batch,int Channel,
                                    int Height, int Width,int K)
{
    __shared__ float tileA[TILE_WIDTH][TILE_WIDTH];     
    __shared__ float tileB[TILE_WIDTH][TILE_WIDTH];
    #define in_4d(i3, i2, i1, i0) input[(i3) * (Channel * Height * Width) + (i2) * (Height * Width) + (i1) * (Width) + i0]
    int by = blockIdx.y, bx = blockIdx.x, ty = threadIdx.y, tx = threadIdx.x;
    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;
    size_t ckk = Channel*K*K;
    size_t bhw = Batch*Height_out*Width_out;
    size_t row = by * TILE_WIDTH + ty, col = bx * TILE_WIDTH + tx;
    float val = 0;

    for (int tileId = 0; tileId < (ckk - 1) / TILE_WIDTH + 1; tileId++) {
        if (row < Map_out && tileId * TILE_WIDTH + tx < ckk) {
            tileA[ty][tx] = mask[(size_t) row *ckk  + tileId * TILE_WIDTH + tx];
        } else {
            tileA[ty][tx] = 0;
        }
        if (col < bhw && tileId * TILE_WIDTH + ty < ckk) {
            size_t h_un = (size_t) tileId * TILE_WIDTH + ty;
            size_t w_un = col;
            tileB[ty][tx] = in_4d(
                w_un / (Height_out * Width_out),                
                h_un / (K * K),                                
                (w_un % (Height_out * Width_out)) / Width_out + (h_un % (K * K)) / K,  
                (w_un % (Height_out * Width_out)) % Width_out + (h_un % (K * K)) % K
            );
        } else {
            tileB[ty][tx] = 0;
        }
        __syncthreads();

        if (row < Map_out && col < bhw) {
            for (int i = 0; i < TILE_WIDTH; i++) {
                val += tileA[ty][i] * tileB[i][tx];
            }
        }
        __syncthreads();
    }
    size_t m = row;
    size_t b = col/(Height_out*Width_out);
    size_t h = (col%(Height_out*Width_out))/Width_out;
    size_t w = (col%(Height_out*Width_out))%Width_out;
    size_t index = b*Map_out*Height_out*Width_out+m*Height_out*Width_out+h*Width_out+w;
    if (row < Map_out && col < bhw) {
        output[index] = val;
    }
}

__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // TODO: Allocate memory and copy over the relevant data structures to the GPU
    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;
    int input_size = Batch*Channel*Height*Width*sizeof(float);
    int output_size = Batch*Map_out*Height_out*Width_out*sizeof(float);
    int mask_size = Map_out*Channel*K*K*sizeof(float);
    cudaMalloc((void**)device_input_ptr,input_size);
    cudaMalloc((void**)device_output_ptr,output_size);
    cudaMalloc((void**)device_mask_ptr,mask_size);

    cudaMemcpy(*device_input_ptr,host_input,input_size,cudaMemcpyHostToDevice);
    cudaMemcpy(*device_mask_ptr,host_mask,mask_size,cudaMemcpyHostToDevice);

    // We pass double pointers for you to initialize the relevant device pointers,
    //  which are passed to the other two functions.

    // Useful snippet for error checking
    cudaError_t error = cudaGetLastError();
    if(error != cudaSuccess)
    {
        std::cout<<"CUDA error: "<<cudaGetErrorString(error)<<std::endl;
        exit(-1);
    }

}


__host__ void GPUInterface::conv_forward_gpu(float *device_output, const float *device_input, const float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;
    size_t bhw = Batch*Height_out*Width_out;
    // TODO: Set the kernel dimensions and call the matrix unrolling kernel.
    dim3 unrollblock(BLOCK_SIZE,BLOCK_SIZE);
    dim3 unrollgrid((bhw-1)/BLOCK_SIZE+1,(Map_out-1)/BLOCK_SIZE+1);
    // TODO: Set the kernel dimensions and call the matmul kernel
    conv_kernel<<<unrollgrid, unrollblock>>>(device_mask, device_input, device_output, Map_out, Batch,Channel,Height,Width,K);
    cudaDeviceSynchronize();

}


__host__ void GPUInterface::conv_forward_gpu_epilog(float *host_output, float *device_output, float *device_input, float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // TODO: Copy the output back to host
    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;
    cudaMemcpy(host_output,device_output,sizeof(float)*Map_out*Batch*Height_out*Width_out,cudaMemcpyDeviceToHost);
    // TODO: Free device memory
    cudaFree(device_input);
    cudaFree(device_output);
    cudaFree(device_mask);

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