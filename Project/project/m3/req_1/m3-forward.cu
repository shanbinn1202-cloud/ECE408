#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"
#include <mma.h>
#include <cuda_fp16.h> 
using namespace nvcuda;
#define TILE_WIDTH 16
#define BLOCK_SIZE 16

__global__ void convertFloatToHalfAndPadding(const float* input, __half* output, size_t height, size_t width, size_t padded_height, size_t padded_width) {
    size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    size_t y = blockIdx.y * blockDim.y + threadIdx.y;
    size_t out_index = y*padded_width+x;
    size_t in_index = y*width+x;
    if (x < width && y < height) {
        output[out_index] = __float2half(input[in_index]);
    }else if(x<padded_width && y<padded_height){
        output[out_index] = __float2half(0.0f);
    }
}
__global__ void unpadding(const float* input, float* output,  size_t height, size_t width, size_t padded_height, size_t padded_width) {
    size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    size_t y = blockIdx.y * blockDim.y + threadIdx.y;
    size_t in_index = y*padded_width+x;
    size_t out_index = y*width+x;
    if (x < width && y < height) {
        output[out_index] = input[in_index];}

}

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
__global__ void matrixMultiply(__half* A, __half* B, float* C,
                                int numARows, int numAColumns,
                                int numBRows, int numBColumns,
                                int numCRows, int numCColumns)
{

    size_t by = blockIdx.y, bx = blockIdx.x, ty = threadIdx.y, tx = threadIdx.x;
    size_t wrapM = (bx * blockDim.x + tx) / 32;
    size_t wrapN = by * blockDim.y + ty;
    size_t K = numAColumns;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    for (size_t i = 0; i < K; i += 16) {
        size_t arow = wrapN * 16;
        size_t acol = i;
        size_t brow = i;
        size_t bcol = wrapM * 16;
        if (arow < numARows && acol < numAColumns && brow < numBRows && bcol < numBColumns) {
            if (arow + 16 <= numARows && acol + 16 <= numAColumns) {
                wmma::load_matrix_sync(frag_a, A + arow * K + acol, K);
            } 
            if (brow + 16 <= numBRows && bcol + 16 <= numBColumns) {
                wmma::load_matrix_sync(frag_b, B + brow * numBColumns + bcol, numBColumns);
            } 

            wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
        }
    }
    size_t cRow = wrapN * 16;
    size_t cCol = wrapM * 16;

    if (cRow < numCRows && cCol < numCColumns) {
        wmma::store_matrix_sync(C + cRow * numBColumns + cCol, frag_c, numBColumns, wmma::mem_row_major);
    }
}
 

// Permutes the matmul result.
// The output feature map after matmul is of shape Map_out x Batch x Height_out x Width_out,
// and we need to permute it into Batch x Map_out x Height_out x Width_out.
// You don't need to modify this kernel.
__global__ void matrix_permute_kernel(const float *input, float *output, int Map_out,
                                      int Batch, int image_size) {
    size_t b = blockIdx.y;
    size_t x = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (x < image_size) {
        for (size_t m = 0; m < Map_out; m++) {
            output[b * Map_out * image_size + m * image_size + x] =
                    input[m * Batch * image_size + b * image_size + x];
        }
    }
}

__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    // TODO: Allocate memory and copy over the relevant data structures to the GPU
    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;
    size_t input_size = Batch*Channel*Height*Width*sizeof(float);
    size_t output_size = Batch*Map_out*Height_out*Width_out*sizeof(float);
    size_t mask_size = Map_out*Channel*K*K*sizeof(float);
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
        std::cout<<"CUDA error0: "<<cudaGetErrorString(error)<<std::endl;
        exit(-1);
    }

}


__host__ void GPUInterface::conv_forward_gpu(float *device_output, const float *device_input, const float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    const int Height_out = Height - K + 1;
    const int Width_out = Width - K + 1;

    float *unrolled_matrix;  
    float *matmul_output;    
    cudaMalloc((void**)&unrolled_matrix, (size_t) Batch * Channel * K * K * Height_out * Width_out * sizeof(float));
    cudaMalloc((void**)&matmul_output, (Batch * Map_out * Height_out * Width_out) * sizeof(float));

    // TODO: Set the kernel dimensions and call the matrix unrolling kernel.
    size_t ckk = Channel*K*K;
    size_t bhw = Batch*Height_out*Width_out;
    dim3 unrollblock(BLOCK_SIZE,BLOCK_SIZE);
    dim3 unrollgrid((bhw-1)/BLOCK_SIZE+1,(ckk-1)/BLOCK_SIZE+1);
    matrix_unrolling_kernel<<<unrollgrid,unrollblock>>>(device_input,unrolled_matrix,Batch,Channel,Height,Width,K);
    cudaDeviceSynchronize();
    // TODO: Set the kernel dimensions and call the matmul kernel
    size_t num_unrolled_matrix =(size_t) Batch * Channel * K * K * Height_out * Width_out;
    size_t num_matmul_output = Batch * Map_out * Height_out * Width_out;
    size_t num_device_mask = Map_out*Channel*K*K;
    __half * device_mask_half,*unrolled_matrix_half;
    float *matmul_output_padded;
    size_t num_unrolled_matrix_padding =((ckk + 15) / 16 * 16)*((bhw + 15) / 16 * 16);
    size_t num_mask_padding = ((Map_out + 15) / 16 * 16)*((ckk + 15) / 16 * 16);
    size_t num_matmul_padding = ((Map_out + 15) / 16 * 16)*((bhw + 15) / 16 * 16);
    cudaMalloc((void**)&unrolled_matrix_half, num_unrolled_matrix_padding * sizeof(__half));
    cudaMalloc((void**)&device_mask_half, num_mask_padding* sizeof(__half));
    cudaMalloc((void**)&matmul_output_padded, num_matmul_padding* sizeof(float));
    
    dim3 dimBlock(16,16);
    dim3 dimGrid((bhw-1)/16+1,(ckk-1)/16+1);
    convertFloatToHalfAndPadding<<<dimGrid,dimBlock>>>(unrolled_matrix,unrolled_matrix_half,ckk,bhw, (ckk + 15) / 16 * 16, (bhw + 15) / 16 * 16);
    cudaDeviceSynchronize();
    dim3 dimBlockmask(16,16);
    dim3 dimGridmask((ckk-1)/16+1,(Map_out-1)/16+1);
    convertFloatToHalfAndPadding<<<dimGridmask,dimBlockmask>>>(device_mask,device_mask_half,Map_out,ckk,(Map_out + 15) / 16 * 16,(ckk + 15) / 16 * 16);
    cudaDeviceSynchronize();
    dim3 blockmul(32,16);
    dim3 gridmul(((bhw + 15) / 16),((Map_out + 15) / 16-1)/16+1);
    matrixMultiply<<<gridmul,blockmul>>>(device_mask_half, unrolled_matrix_half, matmul_output_padded, (Map_out + 15) / 16*16, (ckk + 15) / 16 * 16, (ckk + 15) / 16 * 16, (bhw + 15) / 16 * 16, (Map_out + 15) / 16 *16, (bhw + 15) / 16 * 16);
    cudaDeviceSynchronize();
    dim3 dimBlockout(16,16);
    dim3 dimGridout((bhw-1)/16+1,(Map_out-1)/16+1);
    unpadding<<<dimGridout,dimBlockout>>>(matmul_output_padded,matmul_output,Map_out,bhw,(Map_out + 15) / 16 * 16, (bhw + 15) / 16 * 16 );
    cudaDeviceSynchronize();

    // Permute the result of matrix multiplication
    const int out_image_size = Height_out * Width_out;
    dim3 permute_kernel_grid_dim((out_image_size - 1) / BLOCK_SIZE + 1, Batch, 1);
    matrix_permute_kernel<<<permute_kernel_grid_dim, BLOCK_SIZE>>>(
        matmul_output, device_output, Map_out, Batch, out_image_size
    );
    cudaFree(unrolled_matrix_half);
    cudaFree(device_mask_half);
    cudaFree(matmul_output);
    cudaFree(unrolled_matrix);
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