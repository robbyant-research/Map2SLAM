
// -------------------------------------------------------------------
// Copyright (C) 2020 Università degli studi di Milano-Bicocca, iralab
// Author: Daniele Cattaneo (d.cattaneo10@campus.unimib.it)
// Released under Creative Commons
// Attribution-NonCommercial-ShareAlike 4.0 International License.
// http://creativecommons.org/licenses/by-nc-sa/4.0/
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void visibility_kernel2(
    const float* depth, const float* intrinsics, float* output,
    int width, int height, float threshold, int radius)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height || col >= width) return;

    int index = row * width + col;
    float z = depth[index];
    if (z == 0.f) return;
    float fx = intrinsics[0], fy = intrinsics[1];
    float cx = intrinsics[2], cy = intrinsics[3];
    float x = (col - cx) * z / fx;
    float y = (row - cy) * z / fy;
    float norm = sqrtf(x*x + y*y + z*z);
    float toward_x = -x / norm, toward_y = -y / norm, toward_z = -z / norm;

    float total = 0.f;
    for (int quadrant = 0; quadrant < 4; ++quadrant) {
        int first_row = quadrant % 2 ? 0 : -radius;
        int first_col = quadrant / 2 ? 0 : -radius;
        float maximum = -1.f;
        for (int i = first_row; i <= first_row + radius; ++i) {
            for (int j = first_col; j <= first_col + radius; ++j) {
                int r = row + i, c = col + j;
                if (r < 0 || r >= height || c < 0 || c >= width) break;
                float nz = depth[r * width + c];
                if (nz == 0.f) continue;

                float dx = (c - cx) * nz / fx - x;
                float dy = (r - cy) * nz / fy - y;
                float dz = nz - z;
                float length = sqrtf(dx*dx + dy*dy + dz*dz);
                if (length == 0.f) continue;
                float dot = (dx / length) * toward_x + (dy / length) * toward_y
                            + (dz / length) * toward_z;
                maximum = fmaxf(maximum, dot);
            }
        }
        total += maximum;
    }
    if (total >= threshold) output[index] = 0.f;
}

at::Tensor visibility_filter_cuda2(
    at::Tensor depth, at::Tensor intrinsics, at::Tensor output,
    int width, int height, float threshold, int radius)
{
    TORCH_CHECK(depth.is_cuda() && depth.device() == intrinsics.device() && depth.device() == output.device(),
                "Visibility inputs must be on the same CUDA device");
    TORCH_CHECK(depth.is_contiguous() && intrinsics.is_contiguous() && output.is_contiguous(),
                "Visibility inputs must be contiguous");
    TORCH_CHECK(depth.dim() == 2 && depth.size(0) == height && depth.size(1) == width &&
                output.sizes() == depth.sizes() && intrinsics.numel() == 4,
                "Expected equally sized depth rasters and four pinhole parameters");
    dim3 threads(32, 32);
    dim3 blocks((height + 31) / 32, (width + 31) / 32);
    visibility_kernel2<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        depth.data_ptr<float>(), intrinsics.data_ptr<float>(), output.data_ptr<float>(),
        width, height, threshold, radius);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
