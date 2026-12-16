// executor.h - the engine: device buffers, the manifest walk, batching, timing and output files.
//
// Engine<T> is templated on the storage type (float, or half when built with ENABLE_FP16). Arithmetic inside
// kernels is fp32 either way; logits are written as fp32 regardless of T.
#pragma once
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "manifest.h"

template <typename T> class Engine;

enum class ConvMode { Direct, Im2colNaive, Im2colTiled, Im2col, Igemm, IgemmReg, Tensor };
ConvMode parse_conv_mode(const std::string& s);

struct TimingResult {
    std::vector<float> iter_ms;          // one entry per timed iteration (all batches)
    float median_ms = 0.f;
    double images_per_s = 0.0;
    int images = 0, batch = 0, iters = 0, warmup = 0;
    std::string device, precision, conv_mode;
    bool emulation = false;
    int refined = 0;                     // images recomputed in fp32 in the last timed iteration
};

template <typename T>
class Engine {
public:
    Engine(const Manifest& m, const std::string& pack_dir, int batch, ConvMode mode);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // upload every image of the named set (val | dev | debug) to the device
    void load_images(const std::string& set_name);
    // warm-up + timed iterations; each iteration runs the whole set through the network (compute only)
    void run(int warmup, int iters, TimingResult& tr);
    // logits.bin (fp32), top5.bin (int32), timing.json
    void write_outputs(const std::string& outdir, const TimingResult& tr) const;
    // dump/<tensor>.bin for every manifest tensor except image_u8 (requires the set to fit in one batch)
    void dump(const std::string& outdir) const;

    int image_count() const { return n_images_; }

    // fp16 near-tie refinement. fp16 drift moves a gap between two logits by up to about 0.03, so an image whose top-5
    // ranks are closer than that can come out in a different order than the fp32 reference. After every pass, each
    // image with a gap below tau among its top k+1 logits is recomputed by the fp32 refiner engine.
    void set_refiner(Engine<float>* refiner, float tau) { refiner_ = refiner; refine_tau_ = tau; }
    // time every op (and the refinement) with events in the timed iterations; adds a sync per op
    void enable_op_times() { op_ms_.assign(m_.ops.size() + 1, 0.0); }
    // when true (--dump), fused ops still populate intermediate tensors so check.py --layers sees every tensor
    void set_dump_mode(bool on) {
        if (dump_mode_ != on) { dump_mode_ = on; destroy_graph(); }
    }
    // recompute images d_images[rows[i]] and overwrite rows rows[i] of d_logits and d_top5
    void refine_rows(const uint8_t* d_images, const std::vector<int>& rows, float* d_logits, int* d_top5);

private:
    struct Buf {
        std::string name;
        size_t elems_per_img = 0;    // from the manifest tensor shape
        size_t capacity_imgs = 0;    // batch, or the whole set for logits/top5
        bool is_int = false;         // top5
        bool is_f32 = false;         // logits: fp32 in every build
        void* d = nullptr;
        size_t elem_bytes(size_t sizeof_T) const { return is_int ? sizeof(int) : (is_f32 ? sizeof(float) : sizeof_T); }
    };

    const Manifest& m_;
    std::string pack_dir_;
    int batch_;
    ConvMode mode_;
    std::string precision_;

    T* d_weights_ = nullptr;
    uint8_t* d_images_ = nullptr;     // whole image set, uint8 NHWC
    int n_images_ = 0;
    size_t img_bytes_ = 0;
    T* d_scratch_ = nullptr;          // im2col scratch
    size_t scratch_elems_ = 0;
    std::vector<Buf> bufs_;           // parallel to m_.tensors

    Engine<float>* refiner_ = nullptr;
    float refine_tau_ = 0.f;
    int* d_flags_ = nullptr;          // near-tie flag per image of the set
    int* d_rows_ = nullptr;           // refiner: index list of the images to recompute
    size_t rows_capacity_ = 0;
    std::vector<double> op_ms_;       // ms per iteration (whole set) per op, then the refinement; empty = off
    bool dump_mode_ = false;
#ifndef CPU_EMULATION
    cudaStream_t main_stream_ = nullptr;
    cudaStream_t ds_stream_ = nullptr;   // concurrent branch for downsample 1x1 convs sharing op.in in L2
    cudaEvent_t fork_ev_ = nullptr;
    cudaEvent_t join_ev_ = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;   // captured full-set forward pass (rebuilt if load_images is called again)
#endif
    int refine_near_ties();           // returns the number of images recomputed
    void launch_conv_op(const Op& op, int b0, int Bc);
    void destroy_graph();

    T* tensor_ptr(const std::string& name, int b0) const;    // pointer for a batch starting at image b0 (storage type T)
    float* logits_ptr(int b0) const;                         // fp32 logits, full-set buffer
    int* top5_ptr(int b0) const;
    void forward_batch(int b0, int Bc, cudaEvent_t* op_ev = nullptr);
    void upload_weights();
    void alloc_tensors();
};

#ifdef ENABLE_FP16
using FP16Engine = Engine<half>;
#endif
using FP32Engine = Engine<float>;
