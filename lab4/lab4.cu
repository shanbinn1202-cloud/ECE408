#include <wb.h>

#define wbCheck(stmt)                                                     \
  do {                                                                    \
    cudaError_t err = stmt;                                               \
    if (err != cudaSuccess) {                                             \
      wbLog(ERROR, "CUDA error: ", cudaGetErrorString(err));              \
      wbLog(ERROR, "Failed to run stmt ", #stmt);                         \
      return -1;                                                          \
    }                                                                     \
  } while (0)

//@@ Define any useful program-wide constants here
#define MASK_WIDTH 3
#define MASK_RADIUS (MASK_WIDTH / 2)
//@@ Define constant memory for device kernel here
__constant__ float kernel_3d[27];
__global__ void conv3d(float *input, float *output, const int z_size,
                       const int y_size, const int x_size) {
  //@@ Insert kernel code here
  int x = blockIdx.x* blockDim.x + threadIdx.x;
  int y = blockIdx.y* blockDim.y + threadIdx.y;
  int z = blockIdx.z* blockDim.z + threadIdx.z;
  if (z >= z_size || y >= y_size || x >= x_size) return;

  int xt = x - MASK_RADIUS;
  int yt = y - MASK_RADIUS;
  int zt = z - MASK_RADIUS;
  float ret=0.0;
  for(int i=0;i<MASK_WIDTH;i++){
      for(int j=0;j<MASK_WIDTH;j++){
          for(int k=0;k<MASK_WIDTH;k++){
            if (xt+i>=0 && xt+i<x_size && yt+j>=0 && yt+j<y_size && zt+k>=0 && zt+k<z_size){
                int inputZ = zt + k;
                int inputY = yt + j;
                int inputX = xt + i;
                ret+=input[inputZ*y_size*x_size + inputY*x_size+inputX]*kernel_3d[k*9+j*3+i];
            }
    
  }
  }
  }
  output[z*y_size*x_size + y*x_size + x] = ret;

}

int main(int argc, char *argv[]) {
  wbArg_t args;
  int z_size;
  int y_size;
  int x_size;
  int inputLength, kernelLength;
  float *hostInput;
  float *hostKernel;
  float *hostOutput;
  //@@ Initial deviceInput and deviceOutput here.
  float *deviceInput;
  float *deviceOutput;
  args = wbArg_read(argc, argv);

  // Import data
  hostInput = (float *)wbImport(wbArg_getInputFile(args, 0), &inputLength);
  hostKernel =
      (float *)wbImport(wbArg_getInputFile(args, 1), &kernelLength);
  hostOutput = (float *)malloc(inputLength * sizeof(float));

  // First three elements are the input dimensions
  z_size = hostInput[0];
  y_size = hostInput[1];
  x_size = hostInput[2];
  wbLog(TRACE, "The input size is ", z_size, "x", y_size, "x", x_size);
  assert(z_size * y_size * x_size == inputLength - 3);
  assert(kernelLength == 27);


  //@@ Allocate GPU memory here
  // Recall that inputLength is 3 elements longer than the input data
  // because the first  three elements were the dimensions
  cudaMalloc((void**)&deviceInput, (inputLength-3)*sizeof(float));
  cudaMalloc((void**)&deviceOutput, (inputLength-3)*sizeof(float));


  //@@ Copy input and kernel to GPU here
  // Recall that the first three elements of hostInput are dimensions and
  // do
  // not need to be copied to the gpu
  cudaMemcpy(deviceInput,hostInput+3,(inputLength-3)*sizeof(float),cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(kernel_3d,hostKernel,kernelLength*sizeof(float));

  //@@ Initialize grid and block dimensions here
  dim3 blockDim(8,8,8);
  dim3 gridDim((x_size + blockDim.x - 1) / blockDim.x,
               (y_size + blockDim.y - 1) / blockDim.y,
               (z_size + blockDim.z - 1) / blockDim.z);
  //@@ Launch the GPU kernel here
  conv3d<<<gridDim,blockDim>>>(deviceInput,deviceOutput,z_size,y_size,x_size);


  cudaDeviceSynchronize();



  //@@ Copy the device memory back to the host here
  // Recall that the first three elements of the output are the dimensions
  // and should not be set here (they are set below)
  cudaMemcpy(hostOutput + 3,deviceOutput,(inputLength-3)*sizeof(float),cudaMemcpyDeviceToHost);



  // Set the output dimensions for correctness checking
  hostOutput[0] = z_size;
  hostOutput[1] = y_size;
  hostOutput[2] = x_size;
  wbSolution(args, hostOutput, inputLength);

  //@@ Free device memory
  cudaFree(deviceInput);
  cudaFree(deviceOutput);

  // Free host memory
  free(hostInput);
  free(hostOutput);
  return 0;
}

