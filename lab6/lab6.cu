// MP Scan
// Given a list (lst) of length n
// Output its prefix sum = {lst[0], lst[0] + lst[1], lst[0] + lst[1] + ...
// +
// lst[n-1]}

#include <wb.h>

#define BLOCK_SIZE 512 //@@ You can change this

#define wbCheck(stmt)                                                     \
  do {                                                                    \
    cudaError_t err = stmt;                                               \
    if (err != cudaSuccess) {                                             \
      wbLog(ERROR, "Failed to run stmt ", #stmt);                         \
      wbLog(ERROR, "Got CUDA error ...  ", cudaGetErrorString(err));      \
      return -1;                                                          \
    }                                                                     \
  } while (0)
__global__ void first_scan(float *input,float* output,float *blocksum, int len){
  __shared__ float shared_memory[BLOCK_SIZE*2];
  int thread_id = threadIdx.x;
  int idx = blockDim.x * blockIdx.x*2 + threadIdx.x;

  shared_memory[thread_id] = idx < len ? input[idx] : 0.0f;
  shared_memory[thread_id + BLOCK_SIZE] = (idx + BLOCK_SIZE) < len ? input[idx + BLOCK_SIZE] : 0.0f;

  __syncthreads();
  int stride=1;
  while(stride<2*BLOCK_SIZE){
    __syncthreads();
     int index = (threadIdx.x+1)*stride*2 - 1;
     if(index<2*BLOCK_SIZE && (index-stride)>=0){
      shared_memory[index]+=shared_memory[index-stride];
     }
     stride = stride*2;
  }
  __syncthreads();
  if (idx < len) {
    output[idx] = shared_memory[thread_id];
  }
  if(idx+BLOCK_SIZE<len){
    output[idx+BLOCK_SIZE] = shared_memory[thread_id+BLOCK_SIZE];
  }
  if (thread_id == blockDim.x - 1) {
      blocksum[blockIdx.x] = shared_memory[2 * BLOCK_SIZE - 1];
  }
  
}
__global__ void post_scan(float *input, float *output, int len){

  __shared__ float shared_memory[BLOCK_SIZE*2];
  int thread_id = threadIdx.x;
  int idx = blockDim.x * blockIdx.x*2 + threadIdx.x;

  shared_memory[thread_id] = idx<len? input[idx]:0.0f;
  shared_memory[thread_id+BLOCK_SIZE] = (idx+BLOCK_SIZE)<len? input[idx+BLOCK_SIZE]:0.0f;
  __syncthreads();

  int stride = BLOCK_SIZE/2;
  while(stride > 0) {
    __syncthreads();
    int index = (threadIdx.x+1)*stride*2 - 1;
    if ((index+stride) < 2*BLOCK_SIZE)  
      shared_memory[index+stride] += shared_memory[index];
    stride = stride / 2;   
  }
  __syncthreads();
  if (idx < len) {
    output[idx] = shared_memory[thread_id];
  }
  if (idx + BLOCK_SIZE < len) {
    output[idx + BLOCK_SIZE] = shared_memory[thread_id + BLOCK_SIZE];
  }

}
__global__ void scan_sum(float *blocksum, int len){
    __shared__ float shared_blocksum[BLOCK_SIZE];
    int idx = threadIdx.x;
    if (idx < len) {
        shared_blocksum[idx] = blocksum[idx];
    }
    else {
        shared_blocksum[idx] = 0.0f;
    }
    __syncthreads(); 
    for (int offset = 1; offset < blockDim.x; offset *= 2) {
        if (idx >= offset) {
            shared_blocksum[idx] += shared_blocksum[idx - offset];
        }
        __syncthreads();
    }
    if (idx < len) {
        blocksum[idx] = shared_blocksum[idx];
    }
}
__global__ void scan(float *output, float *blocksum, int len) {
  //@@ Modify the body of this function to complete the functionality of
  //@@ the scan on the device
  //@@ You may need multiple kernel calls; write your kernels before this
  //@@ function and call them from the host
  int idx = blockIdx.x * blockDim.x*2 + threadIdx.x;

  if(blockIdx.x>=1){
    if (idx < len) {
      output[idx] += blocksum[blockIdx.x-1];
    }
    if (idx + BLOCK_SIZE < len) {
      output[idx + BLOCK_SIZE] += blocksum[blockIdx.x-1];
    }
  }
}

int main(int argc, char **argv) {
  wbArg_t args;
  float *hostInput;  // The input 1D list
  float *hostOutput; // The output list
  float *deviceInput;
  float *firstOutput;
  float *deviceOutput;
  float *blocksums;
  int numElements; // number of elements in the list

  args = wbArg_read(argc, argv);

  // Import data and create memory on host
  // The number of input elements in the input is numElements
  hostInput = (float *)wbImport(wbArg_getInputFile(args, 0), &numElements);
  hostOutput = (float *)malloc(numElements * sizeof(float));


  // Allocate GPU memory.
  wbCheck(cudaMalloc((void **)&deviceInput, numElements * sizeof(float)));
  wbCheck(cudaMalloc((void **)&deviceOutput, numElements * sizeof(float)));
  wbCheck(cudaMalloc((void **)&firstOutput, numElements * sizeof(float)));
  wbCheck(cudaMalloc((void **)&blocksums, ((numElements + BLOCK_SIZE - 1) / BLOCK_SIZE) * sizeof(float)));
  int sumn = (numElements + BLOCK_SIZE - 1) / BLOCK_SIZE;
  // Clear output memory.
  wbCheck(cudaMemset(deviceOutput, 0, numElements * sizeof(float)));

  // Copy input memory to the GPU.
  wbCheck(cudaMemcpy(deviceInput, hostInput, numElements * sizeof(float),
                     cudaMemcpyHostToDevice));

  //@@ Initialize the grid and block dimensions here
  dim3 blockDim(BLOCK_SIZE,1,1);
  dim3 gridDim((numElements - 1) / (BLOCK_SIZE*2) + 1 , 1, 1);

  //@@ Modify this to complete the functionality of the scan
  //@@ on the deivce
  first_scan<<<gridDim, blockDim>>>(deviceInput,firstOutput, blocksums, numElements);
  cudaDeviceSynchronize();
  post_scan<<<gridDim, blockDim>>>(firstOutput, deviceOutput, numElements);
  cudaDeviceSynchronize();
  scan_sum<<<1,BLOCK_SIZE>>>(blocksums,sumn);
  cudaDeviceSynchronize();
  scan<<<gridDim, blockDim>>>(deviceOutput, blocksums, numElements);
  cudaDeviceSynchronize();

  // Copying output memory to the CPU
  wbCheck(cudaMemcpy(hostOutput, deviceOutput, numElements * sizeof(float),
                     cudaMemcpyDeviceToHost));


  //@@  Free GPU Memory
  cudaFree(firstOutput);
  cudaFree(blocksums);
  cudaFree(deviceInput);
  cudaFree(deviceOutput);

  wbSolution(args, hostOutput, numElements);

  free(hostInput);
  free(hostOutput);

  return 0;
}

