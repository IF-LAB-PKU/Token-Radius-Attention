#include <cuda_runtime.h>
#include <cmath>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

__device__ __forceinline__ float get_decay(const float* decay_table, int dist) {
    return decay_table[dist];
}

extern "C" __global__ void spatio_entropy_mask_kernel(
    bool* out_mask,
    const float* base_radius,
    const float* entropy_values,
    const float* decay_table,
    int num_blocks, int block_size, int num_frame,
    int token_per_frame, int video_text_border,
    int mask_heads, int frame_w, int frame_h,
    int video_token_num,
    float spatial_weight, float entropy_weight, int model_is_wan,
    const float* layout_pos, int has_layout,
    const float* block_bbox, const int* block_frame_min,
    const int* block_frame_max, const float* block_max_radius
) {
    int key_block   = blockIdx.x;
    int query_block = blockIdx.y;
    int head        = blockIdx.z;
    int head_stride = num_blocks * num_blocks;

    // Fast-path: text region
    if (query_block >= video_text_border || key_block >= video_text_border) {
        out_mask[head * head_stride + query_block * num_blocks + key_block] = true;
        return;
    }
    // Fast-path: global diagonal
    if (query_block == key_block) {
        out_mask[head * head_stride + query_block * num_blocks + key_block] = true;
        return;
    }

    // Per-frame-pair local block diagonal (matches Python)
    for (int fi = 0; fi < num_frame; ++fi) {
        int q_start = (fi * token_per_frame) / block_size;
        int q_rem = (fi * token_per_frame) % block_size;
        int q_len = q_rem + ((token_per_frame - 1) / block_size + 1) * block_size;
        int q_blocks = (q_len + block_size - 1) / block_size;
        int q_local_block = query_block - q_start;
        if (q_local_block < 0 || q_local_block >= q_blocks) continue;
        for (int fj = 0; fj < num_frame; ++fj) {
            int k_start = (fj * token_per_frame) / block_size;
            int k_rem = (fj * token_per_frame) % block_size;
            int k_len = k_rem + ((token_per_frame - 1) / block_size + 1) * block_size;
            int k_blocks = (k_len + block_size - 1) / block_size;
            int k_local_block = key_block - k_start;
            if (k_local_block >= 0 && k_local_block < k_blocks &&
                q_local_block == k_local_block) {
                out_mask[head * head_stride + query_block * num_blocks + key_block] = true;
                return;
            }
        }
    }

    // Near/far early-exit: definitely discard if blocks are too far apart
    if (block_bbox != nullptr && block_max_radius != nullptr) {
        float d_min;
        float qy_min = block_bbox[query_block * 4 + 0];
        float qy_max = block_bbox[query_block * 4 + 1];
        float qx_min = block_bbox[query_block * 4 + 2];
        float qx_max = block_bbox[query_block * 4 + 3];
        float ky_min = block_bbox[key_block * 4 + 0];
        float ky_max = block_bbox[key_block * 4 + 1];
        float kx_min = block_bbox[key_block * 4 + 2];
        float kx_max = block_bbox[key_block * 4 + 3];
        float dy = fmaxf(0.0f, fmaxf(qy_min - ky_max, ky_min - qy_max));
        float dx = fmaxf(0.0f, fmaxf(qx_min - kx_max, kx_min - qx_max));
        d_min = sqrtf(dy * dy + dx * dx);

        int qf_min = block_frame_min[query_block];
        int qf_max = block_frame_max[query_block];
        int kf_min = block_frame_min[key_block];
        int kf_max = block_frame_max[key_block];
        int min_frame_dist;
        if (qf_max < kf_min) min_frame_dist = kf_min - qf_max;
        else if (kf_max < qf_min) min_frame_dist = qf_min - kf_max;
        else min_frame_dist = 0;

        float max_r = block_max_radius[head * video_text_border + query_block];
        float max_threshold = max_r * decay_table[min_frame_dist];
        if (max_threshold < 1.0f) max_threshold = 1.0f;

        // Wan: frame 0 gets full attention from all frames (see per-token keep=true below).
        // Early-exit must not discard key blocks that belong to frame 0.
        bool key_is_frame0 = (model_is_wan && kf_max == 0);
        if (!key_is_frame0 && d_min * spatial_weight > max_threshold) {
            out_mask[head * head_stride + query_block * num_blocks + key_block] = false;
            return;
        }
    }

    int q_lane = threadIdx.x;
    int q_global = query_block * block_size + q_lane;
    bool q_valid = (q_global < video_token_num);
    int frame_i  = q_global / token_per_frame;
    int q_local  = q_global - frame_i * token_per_frame;

    float q_radius = 0.0f;
    if (q_valid) {
        int r_idx = head * num_frame * token_per_frame + frame_i * token_per_frame + q_local;
        q_radius = base_radius[r_idx];
    }
    float q_y, q_x;
    if (has_layout) {
        q_y = layout_pos[q_local * 2];
        q_x = layout_pos[q_local * 2 + 1];
    } else {
        q_y = (float)(q_local / frame_w);
        q_x = (float)(q_local % frame_w);
    }

    __shared__ int true_counts[128];
    if (q_lane < block_size) true_counts[q_lane] = 0;
    __syncthreads();

    for (int kc = 0; kc < block_size; kc++) {
        int k_global = key_block * block_size + kc;
        bool k_valid = (k_global < video_token_num);
        int frame_j  = k_global / token_per_frame;
        int k_local  = k_global - frame_j * token_per_frame;

        bool keep = false;
        if (q_valid && k_valid) {
            if (model_is_wan && frame_j == 0) {
                keep = true;
            } else {
                int dist = abs(frame_i - frame_j);
                float decay = get_decay(decay_table, dist);
                float threshold = q_radius * decay;
                if (threshold < 1.0f) threshold = 1.0f;
                if (threshold > q_radius) threshold = q_radius;

                float distance;
                float k_y, k_x;
                if (has_layout) {
                    k_y = layout_pos[k_local * 2];
                    k_x = layout_pos[k_local * 2 + 1];
                } else {
                    k_y = (float)(k_local / frame_w);
                    k_x = (float)(k_local % frame_w);
                }
                float dy = q_y - k_y;
                float dx = q_x - k_x;
                distance = sqrtf(dy * dy + dx * dx) * spatial_weight;
                if (entropy_weight != 0.0f) {
                    int eb = head * num_frame * token_per_frame + frame_j * token_per_frame;
                    float er = entropy_values[eb + q_local];
                    float ec = entropy_values[eb + k_local];
                    distance += fabsf(er - ec) * entropy_weight;
                }
                keep = (distance <= threshold);
            }
        }

        unsigned ballot = __ballot_sync(__activemask(), keep);
        int pop = __popc(ballot);

        __shared__ int warp_sums[4][128];
        int lane_id = threadIdx.x & 31;
        int warp_id = threadIdx.x >> 5;
        if (lane_id == 0) warp_sums[warp_id][kc] = pop;
        __syncthreads();

        if (threadIdx.x == 0) {
            int total = 0;
            int nw = (block_size + 31) >> 5;
            for (int w = 0; w < nw; w++) total += warp_sums[w][kc];
            true_counts[kc] = total;
        }
        __syncthreads();
    }

    __shared__ int nonzero_cols;
    __shared__ int high_cols;
    if (threadIdx.x == 0) { nonzero_cols = 0; high_cols = 0; }
    __syncthreads();

    for (int kc = threadIdx.x; kc < block_size; kc += blockDim.x) {
        int tc = true_counts[kc];
        if (tc > 0) {
            atomicAdd(&nonzero_cols, 1);
            if (tc * 3 > block_size) atomicAdd(&high_cols, 1);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        bool out = (nonzero_cols > 0) && (high_cols * 10 > nonzero_cols * 6);
        out_mask[head * head_stride + query_block * num_blocks + key_block] = out;
    }
}

// ---- Host-side launcher ----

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
) {
    c10::cuda::CUDAGuard device_guard(base_radius.device());
    auto options = torch::TensorOptions().dtype(torch::kBool).device(base_radius.device());
    auto out_mask = torch::zeros({mask_heads, num_blocks, num_blocks}, options);

    dim3 grid(num_blocks, num_blocks, mask_heads);
    dim3 block(block_size);

    bool has_layout = (layout_pos.numel() > 0);
    bool has_block_meta = (block_bbox.numel() > 0);
    auto stream = at::cuda::getCurrentCUDAStream();
    spatio_entropy_mask_kernel<<<grid, block, 0, stream>>>(
        out_mask.data_ptr<bool>(),
        base_radius.data_ptr<float>(),
        entropy_values.data_ptr<float>(),
        decay_table.data_ptr<float>(),
        num_blocks, block_size, num_frame,
        token_per_frame, video_text_border,
        mask_heads, frame_w, frame_h,
        video_token_num,
        spatial_weight, entropy_weight,
        model_is_wan ? 1 : 0,
        has_layout ? layout_pos.data_ptr<float>() : nullptr,
        has_layout ? 1 : 0,
        has_block_meta ? block_bbox.data_ptr<float>() : nullptr,
        has_block_meta ? block_frame_min.data_ptr<int>() : nullptr,
        has_block_meta ? block_frame_max.data_ptr<int>() : nullptr,
        has_block_meta ? block_max_radius.data_ptr<float>() : nullptr
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (mask_heads == 1) {
        out_mask = out_mask.squeeze(0);
    }
    return out_mask;
}
