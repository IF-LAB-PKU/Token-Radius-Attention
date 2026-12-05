#include <torch/extension.h>

namespace py = pybind11;

// Declared in spatio_entropy_mask.cu
at::Tensor launch_spatio_entropy_mask(
    at::Tensor base_radius,
    at::Tensor entropy_values,
    at::Tensor decay_table,
    int num_blocks, int block_size, int num_frame,
    int token_per_frame, int video_text_border,
    int video_token_num, int mask_heads,
    int frame_w, int frame_h,
    float spatial_weight, float entropy_weight,
    bool model_is_wan,
    at::Tensor layout_pos,
    at::Tensor block_bbox,
    at::Tensor block_frame_min,
    at::Tensor block_frame_max,
    at::Tensor block_max_radius
);

at::Tensor compute_base_radius_cuda(
    at::Tensor entropy,
    at::Tensor lut_edges,
    at::Tensor lut_radii
) {
    int num_bins = lut_radii.size(0);
    auto bin_ids = at::bucketize(entropy, lut_edges, false, true);
    bin_ids = bin_ids.clamp(0, num_bins - 1);
    auto flat_ids = bin_ids.flatten();
    auto base_radius = lut_radii.index_select(0, flat_ids).view(entropy.sizes());
    return base_radius;
}

at::Tensor precompute_decay_table_cuda(int num_frame, float decay_factor) {
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto table = torch::empty({num_frame + 1}, options);
    auto host = torch::empty({num_frame + 1}, torch::TensorOptions().dtype(torch::kFloat32));
    float* h = host.data_ptr<float>();
    for (int d = 0; d <= num_frame; d++) {
        if (d <= 1) { h[d] = 1.0f; }
        else {
            int group = 32 - __builtin_clz(d);
            float divisor = (float)(1 << (group - 1));
            h[d] = fmaxf(decay_factor / divisor, 0.0f);
        }
    }
    table.copy_(host);
    return table;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("precompute_decay_table", &precompute_decay_table_cuda, "Precompute decay table");
    m.def("compute_base_radius", &compute_base_radius_cuda, "Batch LUT lookup");
    m.def("build_spatio_entropy_mask_cuda", &launch_spatio_entropy_mask,
          "Build spatio-entropy block mask via CUDA kernel",
          py::arg("base_radius"),
          py::arg("entropy_values"),
          py::arg("decay_table"),
          py::arg("num_blocks"),
          py::arg("block_size"),
          py::arg("num_frame"),
          py::arg("token_per_frame"),
          py::arg("video_text_border"),
          py::arg("video_token_num"),
          py::arg("mask_heads"),
          py::arg("frame_w"),
          py::arg("frame_h"),
          py::arg("spatial_weight"),
          py::arg("entropy_weight"),
          py::arg("model_is_wan"),
          py::arg("layout_pos"),
          py::arg("block_bbox"),
          py::arg("block_frame_min"),
          py::arg("block_frame_max"),
          py::arg("block_max_radius"));
}
