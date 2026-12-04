// -------------------------------------------------------------------
// Copyright (C) 2020 Università degli studi di Milano-Bicocca, iralab
// Author: Daniele Cattaneo (d.cattaneo10@campus.unimib.it)
// Released under Creative Commons
// Attribution-NonCommercial-ShareAlike 4.0 International License.
// http://creativecommons.org/licenses/by-nc-sa/4.0/
// -------------------------------------------------------------------
#include <torch/extension.h>
#include <vector>

at::Tensor visibility_filter_cuda2(
    at::Tensor depth, at::Tensor intrinsics, at::Tensor output,
    int width, int height, float threshold, int radius);

std::vector<at::Tensor> frustum_cull_cuda(
    at::Tensor points, at::Tensor rotation, at::Tensor translation,
    float fx, float fy, float cx, float cy, int width, int height,
    float near_plane, float far_plane);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("visibility2", &visibility_filter_cuda2, "Filter occluded depth pixels");
    m.def("frustum_cull", &frustum_cull_cuda, "Project TLS points and return depth and point IDs");
}
