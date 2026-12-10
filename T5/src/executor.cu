// executor.cu - Engine<T> implementation. Host code only; every kernel is reached through the launch_* functions
// declared in kernels.h, so replacing a kernel never requires touching this file. The places you might touch it:
//   * forward_batch(): to fuse ops (e.g. stem conv + maxpool) or to add a new ConvMode
//   * alloc_tensors(): to re-plan buffers (ping-pong instead of one buffer per tensor)
#include "executor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "kernels.h"
#include "nlohmann/json.hpp"

namespace {

std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    f.seekg(0, std::ios::end);
    std::vector<char> buf((size_t)f.tellg());
    f.seekg(0);
    f.read(buf.data(), (std::streamsize)buf.size());
    return buf;
}

std::string join(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    char last = a.back();
    return (last == '/' || last == '\\') ? a + b : a + "/" + b;
}

void write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write((const char*)data, (std::streamsize)bytes);
}

template <typename T> const char* precision_name();
template <> const char* precision_name<float>() { return "fp32"; }
#ifdef ENABLE_FP16
template <> const char* precision_name<half>() { return "fp16"; }
#endif

Epi parse_epi(const std::string& e) {
    if (e == "none") return Epi::None;
    if (e == "relu") return Epi::Relu;
    return Epi::AddRelu;
}

// records ev[1], waits for it, and returns the ms since ev[0]
float record_elapsed(cudaEvent_t* ev) {
    CUDA_CHECK(cudaEventRecord(ev[1]));
    CUDA_CHECK(cudaEventSynchronize(ev[1]));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev[0], ev[1]));
    return ms;
}

#ifndef CPU_EMULATION
struct ScopedStream {
    cudaStream_t prev;
    explicit ScopedStream(cudaStream_t s) : prev(active_cuda_stream()) { active_cuda_stream() = s; }
    ~ScopedStream() { active_cuda_stream() = prev; }
};
#endif

}  // namespace

ConvMode parse_conv_mode(const std::string& s) {
    if (s == "direct") return ConvMode::Direct;
    if (s == "im2col-naive") return ConvMode::Im2colNaive;
    if (s == "im2col-tiled") return ConvMode::Im2colTiled;
    if (s == "im2col") return ConvMode::Im2col;
    if (s == "igemm") return ConvMode::Igemm;
    if (s == "igemm-reg") return ConvMode::IgemmReg;
    if (s == "tensor") return ConvMode::Tensor;
    throw std::runtime_error("unknown --conv mode: " + s + " (direct | im2col-naive | im2col-tiled | im2col | igemm | igemm-reg | tensor)");
}

const char* conv_mode_name(ConvMode mode) {
    switch (mode) {
        case ConvMode::Direct: return "direct";
        case ConvMode::Im2colNaive: return "im2col-naive";
        case ConvMode::Im2colTiled: return "im2col-tiled";
        case ConvMode::Im2col: return "im2col";
        case ConvMode::Igemm: return "igemm";
        case ConvMode::IgemmReg: return "igemm-reg";
        case ConvMode::Tensor: return "tensor";
    }
    throw std::runtime_error("invalid convolution mode");
}

// ------------------------------------------------------------------------------------------------ construction
template <typename T>
Engine<T>::Engine(const Manifest& m, const std::string& pack_dir, int batch, ConvMode mode)
    : m_(m), pack_dir_(pack_dir), batch_(batch), mode_(mode), precision_(precision_name<T>()) {
    if (batch_ < 1) throw std::runtime_error("batch must be >= 1");
    img_bytes_ = (size_t)m_.image_shape[0] * m_.image_shape[1] * m_.image_shape[2];
    upload_weights();
    alloc_tensors();
#ifndef CPU_EMULATION
    CUDA_CHECK(cudaStreamCreate(&main_stream_));
    // Non-blocking so downsample overlap stays concurrent even when the caller runs on legacy stream 0 (warmup == 0).
    CUDA_CHECK(cudaStreamCreateWithFlags(&ds_stream_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming));
#endif
}

template <typename T>
void Engine<T>::destroy_graph() {
#ifndef CPU_EMULATION
    if (graph_exec_) {
        cudaGraphExecDestroy(graph_exec_);
        graph_exec_ = nullptr;
    }
#endif
}

template <typename T>
Engine<T>::~Engine() {
    destroy_graph();
#ifndef CPU_EMULATION
    if (fork_ev_) cudaEventDestroy(fork_ev_);
    if (join_ev_) cudaEventDestroy(join_ev_);
    if (ds_stream_) cudaStreamDestroy(ds_stream_);
    if (main_stream_) cudaStreamDestroy(main_stream_);
#endif
    for (auto& b : bufs_) if (b.d && b.name != "image_u8") cudaFree(b.d);
    if (d_weights_) cudaFree(d_weights_);
    if (d_images_) cudaFree(d_images_);
    if (d_scratch_) cudaFree(d_scratch_);
    if (d_flags_) cudaFree(d_flags_);
    if (d_rows_) cudaFree(d_rows_);
}

template <typename T>
void Engine<T>::upload_weights() {
    const std::string& file = (precision_ == "fp16") ? m_.weights_fp16 : m_.weights_fp32;
    std::vector<char> blob = read_file(join(pack_dir_, file));
    if (blob.size() != m_.weight_elems * sizeof(T))
        throw std::runtime_error("weights file size does not match manifest.weights.elements");
    CUDA_CHECK(cudaMalloc(&d_weights_, blob.size()));
    CUDA_CHECK(cudaMemcpy(d_weights_, blob.data(), blob.size(), cudaMemcpyHostToDevice));
}

template <typename T>
void Engine<T>::alloc_tensors() {
    bufs_.resize(m_.tensors.size());
    for (size_t i = 0; i < m_.tensors.size(); ++i) {
        const auto& t = m_.tensors[i];
        Buf& b = bufs_[i];
        b.name = t.name;
        b.elems_per_img = t.elems;
        b.is_int = (t.name == "top5");
        b.is_f32 = (t.name == "logits");
        if (t.name == "image_u8") continue;                    // points into d_images_ per batch
        b.capacity_imgs = (size_t)batch_;                      // logits/top5 are re-sized in load_images()
        size_t bytes = b.elems_per_img * b.capacity_imgs * b.elem_bytes(sizeof(T));
        CUDA_CHECK(cudaMalloc(&b.d, bytes));
    }
    // im2col scratch: the largest A over all convs at this batch size
    scratch_elems_ = 0;
    if (mode_ == ConvMode::Im2colNaive || mode_ == ConvMode::Im2colTiled || mode_ == ConvMode::Im2col) {
        for (const auto& op : m_.ops) {
            if (op.type != OpType::Conv) continue;
            ConvParams p{batch_, op.in_hw[0], op.in_hw[1], op.cin, op.out_hw[0], op.out_hw[1], op.cout, op.k, op.stride, op.pad, Epi::None};
            scratch_elems_ = std::max(scratch_elems_, im2col_scratch_elems(p));
        }
        CUDA_CHECK(cudaMalloc(&d_scratch_, scratch_elems_ * sizeof(T)));
    }
}

template <typename T>
void Engine<T>::load_images(const std::string& set_name) {
    destroy_graph();
    auto it = m_.image_sets.find(set_name);
    if (it == m_.image_sets.end()) throw std::runtime_error("unknown image set " + set_name);
    const ImageSet& s = it->second;
    std::vector<char> blob = read_file(join(pack_dir_, s.images));
    if (blob.size() != (size_t)s.count * img_bytes_) throw std::runtime_error("image file size mismatch for set " + set_name);
    n_images_ = s.count;
    if (d_images_) cudaFree(d_images_);
    CUDA_CHECK(cudaMalloc(&d_images_, blob.size()));
    CUDA_CHECK(cudaMemcpy(d_images_, blob.data(), blob.size(), cudaMemcpyHostToDevice));
    // logits and top5 hold the whole set so nothing has to leave the device inside the timed region
    for (const char* name : {"logits", "top5"}) {
        Buf& b = bufs_[m_.tensor_index.at(name)];
        size_t need = std::max((size_t)n_images_, (size_t)batch_);
        if (need != b.capacity_imgs) {
            cudaFree(b.d);
            b.capacity_imgs = need;
            CUDA_CHECK(cudaMalloc(&b.d, b.elems_per_img * need * b.elem_bytes(sizeof(T))));
        }
    }
}

// ------------------------------------------------------------------------------------------------ pointers
template <typename T>
T* Engine<T>::tensor_ptr(const std::string& name, int b0) const {
    (void)b0;
    const Buf& b = bufs_[m_.tensor_index.at(name)];
    if (b.is_f32 || b.is_int) throw std::runtime_error(name + " is not a storage-type tensor; use logits_ptr/top5_ptr");
    return (T*)b.d;                                                        // per-batch buffer
}
template <typename T>
float* Engine<T>::logits_ptr(int b0) const {
    const Buf& b = bufs_[m_.tensor_index.at("logits")];
    return (float*)b.d + (size_t)b0 * b.elems_per_img;                     // full-set buffer
}
template <typename T>
int* Engine<T>::top5_ptr(int b0) const {
    const Buf& b = bufs_[m_.tensor_index.at("top5")];
    return (int*)b.d + (size_t)b0 * b.elems_per_img;
}

// ------------------------------------------------------------------------------------------------ forward
template <typename T>
void Engine<T>::launch_conv_op(const Op& op, int b0, int Bc) {
    ConvParams p{Bc, op.in_hw[0], op.in_hw[1], op.cin, op.out_hw[0], op.out_hw[1], op.cout, op.k, op.stride, op.pad,
                 parse_epi(op.epilogue)};
    const T* w = d_weights_ + op.w_offset;
    const T* bias = d_weights_ + op.b_offset;
    const T* skip = op.skip.empty() ? nullptr : tensor_ptr(op.skip, b0);
    T* out = tensor_ptr(op.out, b0);
    const T* in = tensor_ptr(op.in, b0);
    switch (mode_) {
        case ConvMode::Direct: launch_conv_direct<T>(p, in, w, bias, skip, out); break;
        case ConvMode::Im2colNaive: launch_conv_im2col_naive<T>(p, in, w, bias, skip, out, d_scratch_); break;
        case ConvMode::Im2colTiled: launch_conv_im2col_t1<T>(p, in, w, bias, skip, out, d_scratch_, false); break;
        case ConvMode::Im2col: launch_conv_im2col_t1<T>(p, in, w, bias, skip, out, d_scratch_, true); break;
        case ConvMode::Igemm: launch_conv_igemm<T>(p, in, w, bias, skip, out); break;
        case ConvMode::IgemmReg: launch_conv_igemm_reg<T>(p, in, w, bias, skip, out); break;
        case ConvMode::Tensor: launch_conv_tensor<T>(p, in, w, bias, skip, out); break;
    }
}

template <typename T>
void Engine<T>::forward_batch(int b0, int Bc, cudaEvent_t* op_ev) {
    const uint8_t* img = d_images_ + (size_t)b0 * img_bytes_;
#ifndef CPU_EMULATION
    std::string pending_ds_out;
    // im2col modes share a single d_scratch_ buffer across convs, so they cannot overlap two convs concurrently.
    const bool allow_ds_overlap = !op_ev && mode_ != ConvMode::Im2colNaive && mode_ != ConvMode::Im2colTiled &&
                                  mode_ != ConvMode::Im2col;
    const cudaStream_t cur_stream = active_cuda_stream();
#endif
    for (size_t oi = 0; oi < m_.ops.size(); ++oi) {
        const Op& op = m_.ops[oi];
#ifndef CPU_EMULATION
        if (!pending_ds_out.empty() && (op.in == pending_ds_out || op.skip == pending_ds_out)) {
            CUDA_CHECK(cudaStreamWaitEvent(cur_stream, join_ev_, 0));
            pending_ds_out.clear();
        }
#endif
        // T5 fusion: normalize -> 7x7/s2 stem conv -> 3x3/s2 maxpool in one kernel for the fp16 tensor path.
        if (mode_ == ConvMode::Tensor && op.type == OpType::Normalize && oi + 2 < m_.ops.size() &&
            m_.ops[oi + 1].type == OpType::Conv && m_.ops[oi + 2].type == OpType::MaxPool &&
            m_.ops[oi + 1].in == op.out && m_.ops[oi + 2].in == m_.ops[oi + 1].out && m_.ops[oi + 1].skip.empty()) {
            const Op& cop = m_.ops[oi + 1];
            const Op& pop = m_.ops[oi + 2];
            NormParams np;
            for (int i = 0; i < 3; ++i) { np.mean[i] = op.mean[i]; np.std[i] = op.std[i]; }
            ConvParams cp{Bc, cop.in_hw[0], cop.in_hw[1], cop.cin, cop.out_hw[0], cop.out_hw[1], cop.cout, cop.k,
                          cop.stride, cop.pad, parse_epi(cop.epilogue)};
            PoolParams pp{Bc, pop.in_hw[0], pop.in_hw[1], pop.c, pop.out_hw[0], pop.out_hw[1], pop.k, pop.stride, pop.pad};
            // During --dump, keep input.bin and stem.bin populated so check.py --layers checks every tensor.
            if (dump_mode_) {
                launch_normalize<T>(img, tensor_ptr(op.out, b0), Bc, m_.image_shape[0], m_.image_shape[1],
                                    m_.image_shape[2], np);
            }
            if (op_ev) CUDA_CHECK(cudaEventRecord(op_ev[0]));
            T* stem_dump = dump_mode_ ? tensor_ptr(cop.out, b0) : nullptr;
            if (launch_stem_maxpool_tensor<T>(img, np, cp, pp, d_weights_ + cop.w_offset, d_weights_ + cop.b_offset,
                                              stem_dump, tensor_ptr(pop.out, b0))) {
                if (op_ev) op_ms_[oi + 1] += record_elapsed(op_ev);   // attribute fused time to the stem conv op
                oi += 2;
                continue;
            }
        }
#ifndef CPU_EMULATION
        // T5 downsample sharing: when two consecutive convs read the same input tensor (e.g. l*b0_conv1 and l*b0_ds),
        // launch the downsample on ds_stream_ concurrently so both share the block input in L2.
        if (allow_ds_overlap && pending_ds_out.empty() && op.type == OpType::Conv && oi + 1 < m_.ops.size() &&
            m_.ops[oi + 1].type == OpType::Conv && m_.ops[oi + 1].in == op.in && m_.ops[oi + 1].skip.empty() &&
            m_.ops[oi + 1].out != op.in && m_.ops[oi + 1].out != op.out) {
            const Op& ds = m_.ops[oi + 1];
            CUDA_CHECK(cudaEventRecord(fork_ev_, cur_stream));
            CUDA_CHECK(cudaStreamWaitEvent(ds_stream_, fork_ev_, 0));
            {
                ScopedStream use_ds(ds_stream_);
                launch_conv_op(ds, b0, Bc);
            }
            CUDA_CHECK(cudaEventRecord(join_ev_, ds_stream_));
            launch_conv_op(op, b0, Bc);
            pending_ds_out = ds.out;
            ++oi;
            continue;
        }
#endif
        if (op_ev) CUDA_CHECK(cudaEventRecord(op_ev[0]));
        switch (op.type) {
            case OpType::Normalize: {
                NormParams np;
                for (int i = 0; i < 3; ++i) { np.mean[i] = op.mean[i]; np.std[i] = op.std[i]; }
                launch_normalize<T>(img, tensor_ptr(op.out, b0), Bc, m_.image_shape[0], m_.image_shape[1], m_.image_shape[2], np);
                break;
            }
            case OpType::Conv:
                launch_conv_op(op, b0, Bc);
                break;
            case OpType::MaxPool: {
                PoolParams p{Bc, op.in_hw[0], op.in_hw[1], op.c, op.out_hw[0], op.out_hw[1], op.k, op.stride, op.pad};
                launch_maxpool<T>(p, tensor_ptr(op.in, b0), tensor_ptr(op.out, b0));
                break;
            }
            case OpType::AvgPool:
                launch_avgpool<T>(Bc, op.in_hw[0] * op.in_hw[1], op.c, tensor_ptr(op.in, b0), tensor_ptr(op.out, b0));
                break;
            case OpType::FC:
                launch_fc<T>(Bc, op.cin, op.cout, tensor_ptr(op.in, b0), d_weights_ + op.w_offset, d_weights_ + op.b_offset,
                             logits_ptr(b0));
                break;
            case OpType::TopK:
                launch_topk(Bc, m_.num_classes, op.topk, logits_ptr(b0), top5_ptr(b0));
                break;
        }
        if (op_ev) op_ms_[oi] += record_elapsed(op_ev);
    }
#ifndef CPU_EMULATION
    if (!pending_ds_out.empty()) CUDA_CHECK(cudaStreamWaitEvent(cur_stream, join_ev_, 0));
#endif
}

template <typename T>
void Engine<T>::run(int warmup, int iters, TimingResult& tr) {
    if (n_images_ == 0) throw std::runtime_error("load_images() first");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    tr.device = prop.name;
    tr.precision = precision_;
    tr.conv_mode = conv_mode_name(mode_);
    tr.images = n_images_;
    tr.batch = batch_;
    tr.iters = iters;
    tr.warmup = warmup;
#ifdef CPU_EMULATION
    tr.emulation = true;
#endif
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    cudaEvent_t op_ev[2];
    if (!op_ms_.empty()) {
        CUDA_CHECK(cudaEventCreate(&op_ev[0]));
        CUDA_CHECK(cudaEventCreate(&op_ev[1]));
    }
#ifndef CPU_EMULATION
    // T5 launch reduction: capture the whole forward-pass batch loop (including downsample fork/join) into one CUDA
    // Graph during warm-up so every timed iteration launches the entire image set with a single cudaGraphLaunch.
    const bool use_graph = op_ms_.empty() && warmup > 0;
    if (use_graph && !graph_exec_) {
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeThreadLocal));
        {
            ScopedStream use_main(main_stream_);
            for (int b0 = 0; b0 < n_images_; b0 += batch_) forward_batch(b0, std::min(batch_, n_images_ - b0), nullptr);
        }
        CUDA_CHECK(cudaStreamEndCapture(main_stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec_, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
#endif
    tr.iter_ms.clear();
    for (int it = 0; it < warmup + iters; ++it) {
        cudaEvent_t* ev = (!op_ms_.empty() && it >= warmup) ? op_ev : nullptr;
#ifndef CPU_EMULATION
        if (use_graph) {
            CUDA_CHECK(cudaEventRecord(start, main_stream_));
            CUDA_CHECK(cudaGraphLaunch(graph_exec_, main_stream_));
            if (refiner_) {
                ScopedStream use_main(main_stream_);
                tr.refined = refine_near_ties();
            }
            CUDA_CHECK(cudaEventRecord(stop, main_stream_));
            CUDA_CHECK(cudaEventSynchronize(stop));
        } else
#endif
        {
            CUDA_CHECK(cudaEventRecord(start));
            for (int b0 = 0; b0 < n_images_; b0 += batch_) forward_batch(b0, std::min(batch_, n_images_ - b0), ev);
            if (refiner_) {
                if (ev) CUDA_CHECK(cudaEventRecord(ev[0]));
                tr.refined = refine_near_ties();
                if (ev) op_ms_.back() += record_elapsed(ev);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
        }
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (it >= warmup) tr.iter_ms.push_back(ms);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    if (!op_ms_.empty()) {
        CUDA_CHECK(cudaEventDestroy(op_ev[0]));
        CUDA_CHECK(cudaEventDestroy(op_ev[1]));
        for (double& ms : op_ms_) ms /= std::max(iters, 1);
    }
    std::vector<float> sorted = tr.iter_ms;
    std::sort(sorted.begin(), sorted.end());
    tr.median_ms = sorted.empty() ? 0.f : sorted[sorted.size() / 2];
    tr.images_per_s = tr.median_ms > 0 ? n_images_ / (tr.median_ms / 1000.0) : 0.0;
}

// ------------------------------------------------------------------------------------------------ fp16 refinement
template <typename T>
int Engine<T>::refine_near_ties() {
    int k = 0;
    for (const auto& op : m_.ops) if (op.type == OpType::TopK) k = op.topk;
    if (!d_flags_) CUDA_CHECK(cudaMalloc(&d_flags_, (size_t)n_images_ * sizeof(int)));
    launch_near_ties(n_images_, m_.num_classes, k, refine_tau_, logits_ptr(0), d_flags_);
    std::vector<int> flags(n_images_);
#ifndef CPU_EMULATION
    CUDA_CHECK(cudaMemcpyAsync(flags.data(), d_flags_, flags.size() * sizeof(int), cudaMemcpyDeviceToHost,
                               active_cuda_stream()));
    CUDA_CHECK(cudaStreamSynchronize(active_cuda_stream()));
#else
    CUDA_CHECK(cudaMemcpy(flags.data(), d_flags_, flags.size() * sizeof(int), cudaMemcpyDeviceToHost));
#endif
    std::vector<int> rows;
    for (int i = 0; i < n_images_; ++i) if (flags[i]) rows.push_back(i);
    refiner_->refine_rows(d_images_, rows, logits_ptr(0), top5_ptr(0));
    return (int)rows.size();
}

template <typename T>
void Engine<T>::refine_rows(const uint8_t* d_images, const std::vector<int>& rows, float* d_logits, int* d_top5) {
    if (rows.empty()) return;
    if (!d_images_) CUDA_CHECK(cudaMalloc(&d_images_, (size_t)batch_ * img_bytes_));   // gather buffer, one batch
    if (rows.size() > rows_capacity_) {
        if (d_rows_) cudaFree(d_rows_);
        rows_capacity_ = rows.size();
        CUDA_CHECK(cudaMalloc(&d_rows_, rows_capacity_ * sizeof(int)));
    }
#ifndef CPU_EMULATION
    CUDA_CHECK(cudaMemcpyAsync(d_rows_, rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice,
                               active_cuda_stream()));
#else
    CUDA_CHECK(cudaMemcpy(d_rows_, rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice));
#endif
    const size_t logit_bytes = bufs_[m_.tensor_index.at("logits")].elems_per_img * sizeof(float);
    const size_t top5_bytes = bufs_[m_.tensor_index.at("top5")].elems_per_img * sizeof(int);
    for (size_t r0 = 0; r0 < rows.size(); r0 += batch_) {
        int Bc = (int)std::min(rows.size() - r0, (size_t)batch_);
        launch_copy_rows(d_images_, nullptr, d_images, d_rows_ + r0, img_bytes_, Bc);
        forward_batch(0, Bc);
        launch_copy_rows(d_logits, d_rows_ + r0, logits_ptr(0), nullptr, logit_bytes, Bc);
        launch_copy_rows(d_top5, d_rows_ + r0, top5_ptr(0), nullptr, top5_bytes, Bc);
    }
}

// ------------------------------------------------------------------------------------------------ outputs
template <typename T>
void Engine<T>::write_outputs(const std::string& outdir, const TimingResult& tr) const {
    // logits are fp32 on the device in every build
    const Buf& lb = bufs_[m_.tensor_index.at("logits")];
    std::vector<float> logits((size_t)n_images_ * lb.elems_per_img);
    CUDA_CHECK(cudaMemcpy(logits.data(), lb.d, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
    write_file(join(outdir, "logits.bin"), logits.data(), logits.size() * sizeof(float));

    const Buf& tb = bufs_[m_.tensor_index.at("top5")];
    std::vector<int> top5((size_t)n_images_ * tb.elems_per_img);
    CUDA_CHECK(cudaMemcpy(top5.data(), tb.d, top5.size() * sizeof(int), cudaMemcpyDeviceToHost));
    write_file(join(outdir, "top5.bin"), top5.data(), top5.size() * sizeof(int));

    nlohmann::json j;
    j["device"] = tr.device;
    j["precision"] = tr.precision;
    j["conv_mode"] = tr.conv_mode;
    j["emulation"] = tr.emulation;
    j["images"] = tr.images;
    j["batch"] = tr.batch;
    j["warmup"] = tr.warmup;
    j["iters"] = tr.iters;
    j["iter_ms"] = tr.iter_ms;
    j["median_ms"] = tr.median_ms;
    j["images_per_s"] = tr.images_per_s;
    if (refiner_) {
        j["refine_tau"] = refine_tau_;
        j["refined_images"] = tr.refined;
    }
    std::ofstream f(join(outdir, "timing.json"));
    f << j.dump(1) << "\n";

    if (op_ms_.empty()) return;
    nlohmann::json ops = nlohmann::json::array();
    for (size_t i = 0; i < m_.ops.size(); ++i)
        ops.push_back({{"name", m_.ops[i].name}, {"type", op_type_name(m_.ops[i].type)}, {"ms", op_ms_[i]}});
    if (refiner_) ops.push_back({{"name", "refine"}, {"type", "refine"}, {"ms", op_ms_.back()}});
    std::ofstream fo(join(outdir, "op_times.json"));
    fo << nlohmann::json{{"device", tr.device}, {"precision", tr.precision}, {"conv_mode", tr.conv_mode}, {"batch", tr.batch},
                         {"images", tr.images}, {"iters", tr.iters}, {"ops", ops}}.dump(1) << "\n";
}

template <typename T>
void Engine<T>::dump(const std::string& outdir) const {
    if (n_images_ > batch_)
        throw std::runtime_error("--dump needs the whole set in one batch: use --batch >= " + std::to_string(n_images_));
    for (const auto& b : bufs_) {
        if (b.name == "image_u8") continue;
        size_t n = (size_t)n_images_ * b.elems_per_img;
        std::string path = join(outdir, b.name + ".bin");
        if (b.is_int) {
            std::vector<int> v(n);
            CUDA_CHECK(cudaMemcpy(v.data(), b.d, n * sizeof(int), cudaMemcpyDeviceToHost));
            write_file(path, v.data(), n * sizeof(int));
        } else if (b.is_f32) {
            std::vector<float> v(n);
            CUDA_CHECK(cudaMemcpy(v.data(), b.d, n * sizeof(float), cudaMemcpyDeviceToHost));
            write_file(path, v.data(), n * sizeof(float));
        } else {
            std::vector<T> raw(n);
            CUDA_CHECK(cudaMemcpy(raw.data(), b.d, n * sizeof(T), cudaMemcpyDeviceToHost));
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = to_f32(raw[i]);
            write_file(path, v.data(), n * sizeof(float));
        }
    }
}

template class Engine<float>;
#ifdef ENABLE_FP16
template class Engine<half>;
#endif
