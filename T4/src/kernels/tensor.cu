// tensor.cu - scaffold for a future tensor-core convolution path.
#include "kernels.h"	//cuda_fp16.h already included by kernels.h
#include <stdexcept>

// Pack two FP16 bit patterns into one 32-bit MMA operand register.
// The first half occupies the low 16 bits; the second occupies the high 16 bits. (little-endian)

__device__ __host__ __forceinline__ uint32_t pack_half2(const __half2 h2) {	return *reinterpret_cast<const uint32_t *>(&h2);}
__device__ __host__ __forceinline__ float lo_half(uint32_t r) { return __half2float(__ushort_as_half((unsigned short)(r & 0xFFFFu))); }
__device__ __host__ __forceinline__ float hi_half(uint32_t r) { return __half2float(__ushort_as_half((unsigned short)(r >> 16))); }

// ------------------------------------------------------------------------------------------ kernel code
// Inputs and outputs use the same NHWC layout and fused epilogue as the other convolution paths.
template <typename T>
__global__ void conv_tensor_kernel(ConvParams p, const T* in, const T* w,
								   const T* bias, const T* skip, T* out) {
	// TODO: implement tensor-core convolution and the bias/skip/ReLU epilogue.
}

// ------------------------------------------------------------------------------------------ host launcher
template <typename T>
void launch_conv_tensor(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
	// Memory assignment: the engine owns and supplies the device input, weights, bias, skip and output.
	// TODO: determine whether additional workspace is needed and arrange its allocation outside timed launches.

	// Kernel launch: choose the grid and block dimensions after implementing conv_tensor_kernel.
	// LAUNCH(conv_tensor_kernel<T>, grid, block, p, in, w, bias, skip, out);
	// CUDA_CHECK(cudaGetLastError());

	// Memory release: the engine releases its buffers; release any additional workspace with its owner.
	throw std::runtime_error("--conv tensor is a placeholder; tensor convolution is not implemented");
}

template void launch_conv_tensor<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_tensor<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif
