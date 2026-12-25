#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <ggml.h>

namespace dtt
{

class Backend;
class ModelFile;
class StaticGraph;

/**
 * The transcriber network (dettato/transcriber/model.py LaneNet) as one static ggml graph over a batch of 8 s windows.
 *
 * Layout: the trunk runs channels-last, ggml ne [C, lane, frame, window], so every pointwise conv is one matmul and the
 * depthwise convs read the same memory through a permuted view. Input: the HCQT of each window, (window, ch, T10, F).
 */
class LaneNet
{
public:
    struct Taps {
        bool hidden = false; // the heads' input, (C, lane, frame) per window
        bool stem = false; // the stem output on lanes 0..87, (C, lane, frame) per window
    };

    /** How the attention layers are computed. */
    enum class Attention {
        Auto, // Fused on a GPU; Explicit on the CPU, where it is exact (the fused op reads an f16 mask) and as fast
        Fused, // ggml_flash_attn_ext; a backend without it for these shapes gets Explicit all the same
        Explicit, // matmul, softmax, matmul
    };

    LaneNet(const ModelFile& mf,
            const Backend& be,
            int batch,
            int frames10,
            Taps taps,
            Attention attention = Attention::Auto);
    ~LaneNet();
    LaneNet(const LaneNet&) = delete;
    LaneNet& operator=(const LaneNet&) = delete;

    int batch() const { return mBatch; }
    int channels() const { return mC; }
    int lanes() const { return mLanes; }
    int framesOut() const { return mT20; }
    int heads() const { return mHeads; }
    int inChannels() const { return mInCh; }
    int bins() const { return mBins; }

    /** hcqt: batch windows of (inChannels, frames10, bins) floats. */
    void run(const float* hcqt);

    /** After run(): the heads' probabilities, ne [heads, lane, frame, window] (heads fastest). */
    void probs(std::vector<float>& out) const;

    /** After run(): ne [C, lane, frame, window]. */
    void hidden(std::vector<float>& out) const;
    void stem(std::vector<float>& out) const;

private:
    struct Block;
    struct Attn;
    struct Gru;
    ggml_tensor* block(ggml_context* ctx, ggml_tensor* x, const Block& w, int dil);
    ggml_tensor* attention(ggml_context* ctx, ggml_tensor* x, const Attn& w, bool time_axis);
    ggml_tensor* gru(StaticGraph& g, ggml_tensor* x, const Gru& w);
    void setInputs(const float* hcqt);

    int mBatch, mT10, mT20, mT40, mC, mLanes, mLanesStem, mBins, mInCh, mHeads, mNH, mGruH, mKt;
    ggml_tensor* mPmixS = nullptr; // [K + 1, P * P] lane-shift indicator, see py/convert.py pmix_shift
    bool mFlashAttn = true; // fused attention (ggml_flash_attn_ext), see Attention

    std::unique_ptr<StaticGraph> mG;
    ggml_tensor* mIn = nullptr;
    ggml_tensor* mPos = nullptr; // I32 [T40], rotary positions
    ggml_tensor* mRevT = nullptr; // I32 [T40], T40-1 .. 0
    ggml_tensor* mRevTN = nullptr; // I32 [T40, N], the same per sequence
    ggml_tensor* mRows = nullptr; // I64 [T40], 0 .. T40-1
    ggml_tensor* mH0 = nullptr; // F32 [H, N, 2], zeros
    ggml_tensor* mProbs = nullptr;
    ggml_tensor* mHidden = nullptr;
    ggml_tensor* mStem = nullptr;
};

} // namespace dtt
