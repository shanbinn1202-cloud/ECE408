// Histogram Equalization

#include <wb.h>

#define HISTOGRAM_LENGTH 256

//@@ insert code here
__global__ void floatTouchar(float *inputImage, unsigned char* ucharImage,int width, int height, int channel ){
  int idxx = blockIdx.x * blockDim.x + threadIdx.x;
  int idxy = blockIdx.y * blockDim.y + threadIdx.y;
  int idxz = blockIdx.z * blockDim.z + threadIdx.z;
  if (idxx<width && idxy < height && idxz<channel){
    int idx = (idxy * width + idxx) * channel + idxz;
    ucharImage[idx] = (unsigned char)(inputImage[idx]*255);
  }
}

__global__ void RGBToGrayScale(unsigned char *ucharImage, unsigned char *grayImage, int width, int height){
  int j= blockIdx.x * blockDim.x + threadIdx.x; 
  int i= blockIdx.y * blockDim.y + threadIdx.y; 
  if(j<width&&i<height){
    int idx = i*width+j;
    int rgbIndex = 3*idx;
    unsigned char r = ucharImage[rgbIndex];      
    unsigned char g = ucharImage[rgbIndex+1];    
    unsigned char b = ucharImage[rgbIndex+2];
    grayImage[idx] = (unsigned char) (0.21*r + 0.71*g + 0.07*b);   
  }
}
__global__ void computeHistogram(unsigned char* grayImage,int *histogram,int width,int height){
  int j= blockIdx.x * blockDim.x + threadIdx.x; 
  int i= blockIdx.y * blockDim.y + threadIdx.y; 
  if(j<width&&i<height){
    int idx = i*width+j;
    unsigned char value = grayImage[idx];
    atomicAdd(&histogram[value], 1);
  }
}
__global__ void computeCDF(int* histogram, float* CDF, int totalPixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float source[256];
    __shared__ float dest[256];
    if (idx < 256) {
        source[idx] = (float)histogram[idx] / totalPixels;
    } else {
        source[idx] = 0.0f;  
    }
    __syncthreads();
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        float temp = (threadIdx.x >= stride) ? source[threadIdx.x - stride] : 0.0f;
        __syncthreads();
        dest[threadIdx.x] = source[threadIdx.x] + temp;
        __syncthreads();
        source[threadIdx.x] = dest[threadIdx.x];
    }
    if (idx < 256) {
        CDF[idx] = source[threadIdx.x];
    }
}

__device__ unsigned char clamp(float x, float start, float end) {
    if (x < start) {
        return start;
    } else if (x > end) {
        return end;
    } else {
        return x;
    }
}

__device__ unsigned char correct_color(int val, const float* cdf) {
    float cdfmin = cdf[0];
    float new_val = 255.0f * (cdf[val] - cdfmin) / (1.0f - cdfmin);
    return clamp(new_val, 0.0f, 255.0f);
}

__global__ void Equalization(unsigned char *ucharImage, float* outputImage,float* CDF,int width, int height, int channel ){
  int idxx = blockIdx.x * blockDim.x + threadIdx.x;
  int idxy = blockIdx.y * blockDim.y + threadIdx.y;
  int idxz = blockIdx.z * blockDim.z + threadIdx.z;
  if (idxx<width && idxy < height && idxz<channel){
    int idx = (idxy * width + idxx) * channel + idxz;
    outputImage[idx] = float(correct_color(ucharImage[idx],CDF)/255.0);
  }
}

int main(int argc, char **argv) {
  wbArg_t args;
  int imageWidth;
  int imageHeight;
  int imageChannels;
  wbImage_t inputImage;
  wbImage_t outputImage;
  float *hostInputImageData;
  float *hostOutputImageData;
  const char *inputImageFile;

  //@@ Insert more code here
  float*d_inputImage;
  unsigned char* d_ucharImage;
  unsigned char* d_grayImage;
  int* histogram;
  float* CDF;
  float *d_outputImage;


  args = wbArg_read(argc, argv); /* parse the input arguments */

  inputImageFile = wbArg_getInputFile(args, 0);

  //Import data and create memory on host
  inputImage = wbImport(inputImageFile);
  imageWidth = wbImage_getWidth(inputImage);
  imageHeight = wbImage_getHeight(inputImage);
  imageChannels = wbImage_getChannels(inputImage);
  outputImage = wbImage_new(imageWidth, imageHeight, imageChannels);


  //@@ insert code here
  cudaMalloc((void**)&d_inputImage, imageWidth * imageHeight * imageChannels * sizeof(float));
cudaMalloc((void**)&d_ucharImage, imageWidth * imageHeight * imageChannels * sizeof(unsigned char));
cudaMalloc((void**)&d_grayImage, imageWidth * imageHeight * sizeof(unsigned char));
cudaMalloc((void**)&histogram, HISTOGRAM_LENGTH * sizeof(int));
cudaMalloc((void**)&CDF, HISTOGRAM_LENGTH * sizeof(float));
cudaMalloc((void**)&d_outputImage, imageWidth * imageHeight * imageChannels * sizeof(float));
  
cudaMemcpy(d_inputImage, wbImage_getData(inputImage), imageWidth * imageHeight * imageChannels * sizeof(float), cudaMemcpyHostToDevice);
int zeroHistogram[HISTOGRAM_LENGTH] = {0};  
cudaMemcpy(histogram, zeroHistogram, HISTOGRAM_LENGTH * sizeof(int), cudaMemcpyHostToDevice);

  dim3 dimBlock(16, 16,3);
  dim3 dimGrid((imageWidth + dimBlock.x - 1) / dimBlock.x, (imageHeight + dimBlock.y - 1) / dimBlock.y,1);

  floatTouchar<<<dimGrid, dimBlock>>>(d_inputImage, d_ucharImage, imageWidth, imageHeight, imageChannels);
  cudaDeviceSynchronize();


  dim3 dimBlock2(16, 16);
  dim3 dimGrid2((imageWidth + dimBlock.x - 1) / dimBlock.x, (imageHeight + dimBlock.y - 1) / dimBlock.y);
  RGBToGrayScale<<<dimGrid2, dimBlock2>>>(d_ucharImage, d_grayImage, imageWidth, imageHeight);
  cudaDeviceSynchronize();


  computeHistogram<<<dimGrid2, dimBlock2>>>(d_grayImage, histogram, imageWidth, imageHeight);
  cudaDeviceSynchronize();

  computeCDF<<<1, HISTOGRAM_LENGTH>>>(histogram, CDF, imageWidth * imageHeight);
  cudaDeviceSynchronize();


  Equalization<<<dimGrid, dimBlock>>>(d_ucharImage, d_outputImage,CDF, imageWidth, imageHeight, imageChannels);
  cudaDeviceSynchronize();
  cudaMemcpy(wbImage_getData(outputImage), d_outputImage, imageWidth * imageHeight * imageChannels * sizeof(float), cudaMemcpyDeviceToHost);

  wbSolution(args, outputImage);

  //@@ insert code here
  cudaFree(d_inputImage);
  cudaFree(d_ucharImage);
  cudaFree(d_grayImage);
  cudaFree(histogram);
  cudaFree(CDF);
  cudaFree(d_outputImage);

  return 0;
}

