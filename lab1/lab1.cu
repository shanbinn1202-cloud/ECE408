// LAB 1
#include <wb.h>

__global__ void vecAdd(float *in1, float *in2, float *out, int len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x ;
    if(i<len) out[i] = in1[i] + in2[i];
}

int main(int argc, char **argv) {
  wbArg_t args;
  int inputLength;
  float *hostInput1;
  float *hostInput2;
  float *hostOutput;
  float *cudainput1;
  float *cudainput2;
  float *cudaoutput;

  args = wbArg_read(argc, argv);
  //@@ Importing data and creating memory on host
  hostInput1 =
      (float *)wbImport(wbArg_getInputFile(args, 0), &inputLength);
  hostInput2 =
      (float *)wbImport(wbArg_getInputFile(args, 1), &inputLength);
  hostOutput = (float *)malloc(inputLength * sizeof(float));

  wbLog(TRACE, "The input length is ", inputLength);

  //@@ Allocate GPU memory here
  cudaMalloc((void **)&cudainput1,inputLength*sizeof(float));
  cudaMalloc((void **)&cudainput2,inputLength*sizeof(float));
  cudaMalloc((void **)&cudaoutput,inputLength*sizeof(float));

  //@@ Copy memory to the GPU here
  cudaMemcpy(cudainput1,hostInput1,inputLength * sizeof(float),cudaMemcpyHostToDevice);
  cudaMemcpy(cudainput2,hostInput2,inputLength * sizeof(float),cudaMemcpyHostToDevice);
  // cudaMemcpy(cudaoutput,hostOutput,inputLength * sizeof(float),cudaMemcpyToDevice)

  //@@ Initialize the grid and block dimensions here
  int blocksize = 256;
  int gridsize = inputLength/blocksize+1;


  //@@ Launch the GPU Kernel here to perform CUDA computation
  vecAdd<<<gridsize, blocksize>>>(cudainput1, cudainput2, cudaoutput, inputLength);
  cudaDeviceSynchronize();
  //@@ Copy the GPU memory back to the CPU here
  cudaMemcpy(hostOutput, cudaoutput, inputLength * sizeof(float), cudaMemcpyDeviceToHost);

  //@@ Free the GPU memory here
  cudaFree(cudainput1);
  cudaFree(cudainput2);
  cudaFree(cudaoutput);

  wbSolution(args, hostOutput, inputLength);

  free(hostInput1);
  free(hostInput2);
  free(hostOutput);

  return 0;
}
