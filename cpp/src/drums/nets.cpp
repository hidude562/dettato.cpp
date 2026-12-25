#include "drums/nets.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>
#include <string>

#include <ggml-cpp.h>

#include "backend.hpp"
#include "common.hpp"
#include "drums/gru_host.hpp"
#include "graph.hpp"
#include "model_file.hpp"
#include "parallel.hpp"

namespace dtt
{

namespace
{
    constexpr float LN_EPS = 1e-5f; // nn.LayerNorm default
    constexpr float GN_EPS = 1e-5f; // nn.GroupNorm default
    constexpr int MAX_NODES = 4096;

    /** A per-channel vector [C] as [1, 1, C, 1], for channels-first (WHCN) tensors. */
    ggml_tensor* chan(ggml_context* ctx, ggml_tensor* v)
    {
        return ggml_reshape_4d(ctx, v, 1, 1, v->ne[0], 1);
    }

    /**
     * Self-attention over the whole sequence, content only: qkv [3 * da, N] (q | k | v, each heads x D) -> [da, N].
     * Flash attention: the N x N scores are never stored.
     */
    ggml_tensor* songAttention(ggml_context* ctx, ggml_tensor* qkv, int heads)
    {
        const int64_t da = qkv->ne[0] / 3, N = qkv->ne[1], D = da / heads;
        const size_t es = ggml_element_size(qkv);
        auto part = [&](int i) {
            ggml_tensor* t = ggml_view_3d(ctx, qkv, D, heads, N, D * es, qkv->nb[1], i * da * es); // [D, H, N]
            return ggml_permute(ctx, t, 0, 2, 1, 3); // [D, N, H]
        };

        // Metal's flash attention kernels start at a head size of 32: zero-pad smaller heads (the scores q.k are
        // unchanged and the padded output channels are zero) and cut the padding off the result.
        const int64_t Dk = std::max<int64_t>(D, 32);
        auto padded = [&](int i) {
            ggml_tensor* t = part(i);
            return Dk == D ? t : ggml_pad(ctx, ggml_cont(ctx, t), static_cast<int>(Dk - D), 0, 0, 0);
        };

        ggml_tensor* o = ggml_flash_attn_ext(
            ctx, padded(0), padded(1), padded(2), nullptr, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
        accF32(o);

        if (Dk != D) {
            o = ggml_cont(ctx, ggml_view_3d(ctx, o, D, heads, N, o->nb[1], o->nb[2], 0)); // [Dk, H, N] -> [D, H, N]
        }

        return ggml_reshape_2d(ctx, o, da, N); // [D, H, N] -> head-major channels, as torch's transpose + reshape
    }

    /**
     * nn.GroupNorm(G, C) + affine on a contiguous [F, T, C, 1] tensor (torch (1, C, T, F)): statistics over each
     * group's channels and the whole (T, F) plane, two passes (the mean, then the mean square of x - mean).
     *
     * ggml_group_norm computes the same, but its kernels parallelise over the groups only (4 workgroups on Vulkan, 4
     * threads on the CPU) for groups of ~17M values on a 4-min song. Here the sums are row reductions that parallelise
     * over rows. On the CPU backend SUM_ROWS, SUB and SQR run as one task, so there the row sums are matrix-vector
     * products with a ones vector (ones: an input of >= max(F, T) ones) and x - mean, d^2 are ADD / MUL.
     */
    ggml_tensor* groupNorm(
        ggml_context* ctx, ggml_tensor* x, int G, float eps, ggml_tensor* gamma, ggml_tensor* beta, ggml_tensor* ones)
    {
        const int64_t A = x->ne[0], B = x->ne[1], C = x->ne[2], k = C / G;
        const float inv_n = 1.0f / static_cast<float>(A * B * k);
        auto rowSums = [&](ggml_tensor* t, int64_t n, int64_t rows) { // [n, rows] -> [rows] (as [1, rows] or [rows, 1])
            t = ggml_reshape_2d(ctx, t, n, rows);

            if (ones == nullptr) {
                return ggml_sum_rows(ctx, t);
            }

            ggml_tensor* y = ggml_mul_mat(ctx, t, ggml_view_1d(ctx, ones, n, 0));
            accF32(y);
            return y;
        };

        auto groupSum = [&](ggml_tensor* t) { // [A, B, C] -> [1, G]
            ggml_tensor* s = rowSums(rowSums(t, A, B * C), B, C); // [C]
            return ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_reshape_2d(ctx, s, k, G)), 1, G);
        };

        auto perChannel = [&](ggml_tensor* g) { // [1, G] -> [1, 1, C, 1]
            return ggml_reshape_4d(ctx, ggml_repeat_4d(ctx, g, k, G, 1, 1), 1, 1, C, 1);
        };

        ggml_tensor* neg_mean = ggml_scale(ctx, groupSum(x), -inv_n); // [1, G]
        ggml_tensor* d = ggml_add(ctx, x, perChannel(neg_mean)); // x - mean
        ggml_tensor* var = ggml_scale_bias(ctx, groupSum(ggml_mul(ctx, d, d)), inv_n, eps); // var + eps

        // gamma / std
        ggml_tensor* a = ggml_div(ctx, ggml_reshape_4d(ctx, gamma, 1, 1, C, 1), perChannel(ggml_sqrt(ctx, var)));
        return ggml_add(ctx, ggml_mul(ctx, d, a), ggml_reshape_4d(ctx, beta, 1, 1, C, 1));
    }
} // namespace

// ----------------------------------------------------------------------------------------------------------- weights
struct DrumStemLayer {
    char kind = 0; // 'c' conv + SiLU, 'r' residual separable block, 'p' max pool
    ggml_tensor *w = nullptr, *b = nullptr, *dw_w = nullptr, *dw_wcl = nullptr, *dw_b = nullptr, *pw_w = nullptr,
                *pw_b = nullptr;
    int pt = 1, pf = 1;
};

struct DrumNets::Net {
    std::vector<DrumStemLayer> stem;
    ggml_tensor *ih_w, *ih_b; // the band GRU's input projections
    DrumBandGru bgru;
    ggml_tensor *tb_dw_w, *tb_dw_b, *tb_pw_w, *tb_pw_b;
    ggml_tensor *gru_ih_w, *gru_ih_b, *gru_out_w, *gru_out_b;
    DrumGru gru;
    ggml_tensor *qkv_w, *qkv_b, *o_w, *o_b;
    ggml_tensor *vel_w, *vel_b, *tw_ih_w, *tw_ih_b;
    std::vector<DrumGru> towers; // one per family of drum keys

    // Every key's head as one row over [the towers' outputs | h]: a family's key reads its tower and h, the other keys
    // (the rest head) h alone. (K, towers * 2 * tower hidden + W) and (K).
    std::vector<float> heads_w, heads_b;
};

struct DrumNets::Expert {
    Net base;
    ggml_tensor *c_w[3], *c_b[3], *n_w[3], *n_b[3], *proj_w, *proj_b, *inp_w, *inp_b;
    std::vector<float> n_w_host[3], n_b_host[3]; // the GroupNorms' affines, for the cq branch in windows
    std::vector<ggml_tensor*> rnn_ih_w, rnn_ih_b;
    std::vector<DrumGru> rnn;
    ggml_tensor *qkv_w, *qkv_b, *ao_w, *ao_b, *ln_w, *ln_b, *delta_w, *delta_b, *timp_w, *timp_b;
    ggml_tensor *gate0_w, *gate0_b, *gate2_w, *gate2_b; // the router
};

/** A DrumNet's outputs over a song: h (N, W), the drum logits (N, K), the drum and velocity probabilities (N, K). */
struct DrumNets::Trunk {
    std::vector<float> h, z, drum, vel;
};

/** An expert's probabilities over a song: drum (N, K), timpani (N, KT), velocity (N, K), and the router's. */
struct DrumNets::ExpertOut {
    std::vector<float> drum, timp, vel;
    float router = 0;
};

namespace
{
    void loadNet(const ModelFile& mf,
                 const std::string& p,
                 const std::string& spec,
                 const std::vector<int32_t>& keys,
                 const std::vector<int32_t>& tower_sizes,
                 const std::vector<int32_t>& tower_keys,
                 DrumNets::Net& n)
    {
        int j = 0;
        size_t pos = 0;

        while (pos <= spec.size()) {
            size_t e = spec.find(',', pos);

            if (e == std::string::npos) {
                e = spec.size();
            }

            std::string tok = spec.substr(pos, e - pos);
            tok.erase(0, tok.find_first_not_of(' '));
            tok.erase(tok.find_last_not_of(' ') + 1);
            const std::string q = format("%s.stem.%d", p.c_str(), j);
            DrumStemLayer l;
            l.kind = tok.at(0);

            if (l.kind == 'c') {
                l.w = mf.tensor(q + ".w");
                l.b = mf.tensor(q + ".b");
            } else if (l.kind == 'r') {
                l.dw_w = mf.tensor(q + ".dw.w");
                l.dw_wcl = mf.tensor(q + ".dw.wcl");
                l.dw_b = mf.tensor(q + ".dw.b");
                l.pw_w = mf.tensor(q + ".pw.w");
                l.pw_b = mf.tensor(q + ".pw.b");
            } else if (l.kind == 'p') {
                l.pt = tok.at(1) - '0';
                l.pf = std::stoi(tok.substr(2));
            } else {
                throw Failure(Error::InvalidCheckpoint, "unknown stem layer " + tok);
            }

            n.stem.push_back(l);
            j++;
            pos = e + 1;
        }

        n.ih_w = mf.tensor(p + ".bgru.ih.w");
        n.ih_b = mf.tensor(p + ".bgru.ih.b");
        n.bgru = DrumBandGru(mf, p);

        n.tb_dw_w = mf.tensor(p + ".t0.dw.w");
        n.tb_dw_b = mf.tensor(p + ".t0.dw.b");
        n.tb_pw_w = mf.tensor(p + ".t0.pw.w");
        n.tb_pw_b = mf.tensor(p + ".t0.pw.b");

        n.gru_ih_w = mf.tensor(p + ".t1.rnn.ih.w");
        n.gru_ih_b = mf.tensor(p + ".t1.rnn.ih.b");
        n.gru_out_w = mf.tensor(p + ".t1.out.w");
        n.gru_out_b = mf.tensor(p + ".t1.out.b");
        n.gru = DrumGru(mf, p + ".t1.rnn");

        n.qkv_w = mf.tensor(p + ".t2.qkv.w");
        n.qkv_b = mf.tensor(p + ".t2.qkv.b");
        n.o_w = mf.tensor(p + ".t2.o.w");
        n.o_b = mf.tensor(p + ".t2.o.b");

        n.vel_w = mf.tensor(p + ".vel.w");
        n.vel_b = mf.tensor(p + ".vel.b");

        n.tw_ih_w = mf.tensor(p + ".tw.ih.w");
        n.tw_ih_b = mf.tensor(p + ".tw.ih.b");

        // the heads as one matrix: the rest head's rows on h, then each family's rows over them
        const auto rest_w = mf.hostF32(p + ".rest.w"); // (K, W)
        const int K = static_cast<int>(keys.size()), W = static_cast<int>(rest_w.size() / keys.size());
        const int nt = static_cast<int>(tower_sizes.size());
        DTT_CHECK_MODEL(nt > 0, "%s has no family towers", p.c_str());

        for (int g = 0; g < nt; g++) {
            n.towers.emplace_back(mf, format("%s.tw%d", p.c_str(), g));
        }

        const int th2 = 2 * n.towers.front().hidden(), in = nt * th2 + W;
        n.heads_b = mf.hostF32(p + ".rest.b");
        n.heads_w.assign(static_cast<size_t>(K) * in, 0.0f);

        for (int k = 0; k < K; k++) {
            std::copy_n(&rest_w[static_cast<size_t>(k) * W], W, &n.heads_w[static_cast<size_t>(k) * in + nt * th2]);
        }

        size_t first_key = 0;

        for (int g = 0; g < nt; g++) {
            const std::string q = format("%s.tw%d", p.c_str(), g);
            const auto head_w = mf.hostF32(q + ".head.w"), head_b = mf.hostF32(q + ".head.b"); // (keys, th2 + W)
            DTT_CHECK_MODEL(static_cast<int>(head_b.size()) == tower_sizes[g]
                                && head_w.size() == head_b.size() * static_cast<size_t>(th2 + W),
                            "%s: head size",
                            q.c_str());

            for (int j = 0; j < tower_sizes[g]; j++) {
                const auto it = std::find(keys.begin(), keys.end(), tower_keys[first_key + j]);
                DTT_CHECK_MODEL(it != keys.end(), "tower key %d is not a drum key", tower_keys[first_key + j]);
                const float* from = &head_w[static_cast<size_t>(j) * (th2 + W)];
                float* row = &n.heads_w[static_cast<size_t>(it - keys.begin()) * in];
                std::fill_n(row, in, 0.0f);
                std::copy_n(from, th2, row + g * th2);
                std::copy_n(from + th2, W, row + nt * th2);
                n.heads_b[static_cast<size_t>(it - keys.begin())] = head_b[j];
            }

            first_key += tower_sizes[g];
        }
    }
} // namespace

// ----------------------------------------------------------------------------------------------------------- graphs
/**
 * What the drum model's graphs of one call share. They are built for the song at hand, computed once and dropped, one
 * after another, so they share a compute buffer, which only grows. On a GPU the experts run side by side and take
 * turns on it.
 */
class DrumNets::Exec
{
public:
    enum class Mode {
        Run,
        Check, // the graphs are checked against the backend's ops and not computed; what is read from them is zero
    };

    explicit Exec(const Backend& be, Mode mode = Mode::Run)
        : mBe(be)
        , mMode(mode)
    {
    }

    Exec(const Exec&) = delete;
    Exec& operator=(const Exec&) = delete;

    /** One graph: the exclusive use of the compute buffer, from its first node to its last read. */
    class Graph
    {
    public:
        explicit Graph(Exec& e)
            : mE(e)
            , mLock(e.mMutex)
            , mG(e.mBe, MAX_NODES, &e.mAlloc)
        {
        }

        ggml_context* ctx() const { return mG.ctx(); }

        /** An input; data must stay valid until compute(). */
        ggml_tensor* input(std::vector<int64_t> ne, const float* data)
        {
            ggml_tensor* t = mG.input(GGML_TYPE_F32, std::move(ne));
            mInputs.emplace_back(t, data);
            return t;
        }

        void output(ggml_tensor* t) { mG.output(t); }

        void compute(const char* what)
        {
            mG.checkOps(what);

            if (mE.mMode == Mode::Check) {
                return;
            }

            mG.allocate(what);

            for (auto& [t, d]: mInputs) {
                DTT_CHECK(t->buffer != nullptr, "%s: an input is not used by the graph", what);
                ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t));
            }

            mG.compute();
        }

        std::vector<float> get(ggml_tensor* t) const
        {
            std::vector<float> v(static_cast<size_t>(ggml_nelements(t)), 0.0f);

            if (mE.mMode == Mode::Run) {
                readTensor(t, v);
            }

            return v;
        }

    private:
        Exec& mE;
        std::unique_lock<std::mutex> mLock;
        StaticGraph mG;
        std::vector<std::pair<ggml_tensor*, const float*>> mInputs;
    };

private:
    const Backend& mBe;
    const Mode mMode;
    std::mutex mMutex;
    ggml_gallocr_ptr mAlloc;
};

DrumNets::DrumNets(const ModelFile& mf, const Backend& be, int cq_chunk)
    : mBe(be)
{
    const std::string p = "dr";
    const auto keys = mf.i32s(p + ".keys");
    mK = static_cast<int>(keys.size());
    mKT = static_cast<int>(mf.i32s(p + ".timpani_keys").size());
    mW = static_cast<int>(mf.u32(p + ".w"));
    mNMel = static_cast<int>(mf.u32(p + ".n_mel"));
    mNCq = static_cast<int>(mf.u32(p + ".n_cq"));
    mChunk = static_cast<int>(mf.u32(p + ".embed_chunk"));
    mMargin = static_cast<int>(mf.u32(p + ".embed_margin"));
    mKitLongAbove = static_cast<int>(mf.u32(p + ".kit_long_above"));
    mAttnHeads = static_cast<int>(mf.u32(p + ".attn.heads"));
    mExHeads = static_cast<int>(mf.u32(p + ".ex.heads"));

    const int k = static_cast<int>(mf.u32(p + ".tb.k"));
    mTbDil = static_cast<int>(mf.u32(p + ".tb.d"));
    mTbPad = mTbDil * (k / 2);
    mThRouter = mf.f32(p + ".th.router");
    mCqChunk = cq_chunk != CQ_CHUNK_AUTO ? cq_chunk : (be.isCpu() ? 12000 : 4000);

    const std::string spec = mf.str(p + ".stem");
    const auto tsz = mf.i32s(p + ".tower_sizes");
    const auto tkeys = mf.i32s(p + ".tower_keys");
    mKit = std::make_unique<Net>();
    loadNet(mf, p + ".kit", spec, keys, tsz, tkeys, *mKit);

    const int n_ex = static_cast<int>(mf.u32(p + ".n_experts"));
    const int layers = static_cast<int>(mf.u32(p + ".ex.layers"));

    for (int i = 0; i < n_ex; i++) {
        auto e = std::make_unique<Expert>();
        const std::string q = format("%s.ex%d", p.c_str(), i);
        loadNet(mf, q + ".base", spec, keys, tsz, tkeys, e->base);

        for (int c = 0; c < 3; c++) {
            e->c_w[c] = mf.tensor(format("%s.cq.c%d.w", q.c_str(), c + 1));
            e->c_b[c] = mf.tensor(format("%s.cq.c%d.b", q.c_str(), c + 1));
            e->n_w[c] = mf.tensor(format("%s.cq.n%d.w", q.c_str(), c + 1));
            e->n_b[c] = mf.tensor(format("%s.cq.n%d.b", q.c_str(), c + 1));
            e->n_w_host[c] = mf.hostF32(format("%s.cq.n%d.w", q.c_str(), c + 1));
            e->n_b_host[c] = mf.hostF32(format("%s.cq.n%d.b", q.c_str(), c + 1));
        }

        e->proj_w = mf.tensor(q + ".cq.proj.w");
        e->proj_b = mf.tensor(q + ".cq.proj.b");
        e->inp_w = mf.tensor(q + ".inp.w");
        e->inp_b = mf.tensor(q + ".inp.b");

        for (int l = 0; l < layers; l++) {
            e->rnn_ih_w.push_back(mf.tensor(format("%s.rnn%d.ih.w", q.c_str(), l)));
            e->rnn_ih_b.push_back(mf.tensor(format("%s.rnn%d.ih.b", q.c_str(), l)));
            e->rnn.emplace_back(mf, format("%s.rnn%d", q.c_str(), l));
        }

        e->qkv_w = mf.tensor(q + ".qkv.w");
        e->qkv_b = mf.tensor(q + ".qkv.b");
        e->ao_w = mf.tensor(q + ".ao.w");
        e->ao_b = mf.tensor(q + ".ao.b");
        e->ln_w = mf.tensor(q + ".ln.w");
        e->ln_b = mf.tensor(q + ".ln.b");
        e->delta_w = mf.tensor(q + ".delta.w");
        e->delta_b = mf.tensor(q + ".delta.b");
        e->timp_w = mf.tensor(q + ".timp.w");
        e->timp_b = mf.tensor(q + ".timp.b");
        e->gate0_w = mf.tensor(q + ".gate0.w");
        e->gate0_b = mf.tensor(q + ".gate0.b");
        e->gate2_w = mf.tensor(q + ".gate2.w");
        e->gate2_b = mf.tensor(q + ".gate2.b");
        mExperts.push_back(std::move(e));
    }

    DTT_CHECK_MODEL(!mExperts.empty(), "no drum experts");
    checkOps();
}

DrumNets::~DrumNets() = default;

std::vector<float>
    DrumNets::embedChunk(Exec& ex, const Net& w, const float* feats, int stride, int a, int b, int threads) const
{
    const int L = b - a, F0 = mNMel;
    std::vector<float> xin(static_cast<size_t>(L) * F0);

    for (int t = 0; t < L; t++) {
        for (int f = 0; f < F0; f++) {
            xin[static_cast<size_t>(t) * F0 + f] = (feats[static_cast<size_t>(a + t) * stride + f] + 5.0f) / 3.0f;
        }
    }

    std::vector<float> gi; // the band GRU's input projections, (N, F, 6m)
    int N = 0, F = 0;
    {
        Exec::Graph graph(ex);
        ggml_context* ctx = graph.ctx();

        // stem. On a GPU everything runs channels-first, [F, T, C, 1] (torch (B, C, T, F)). On the CPU backend the
        // residual blocks run channels-last, [C, F, T, 1]: ggml's CPU depthwise conv is vectorised over channels only
        // in that layout (the channels-first kernel is a scalar loop), and the 1x1 conv becomes a plain matmul instead
        // of im2col + GEMM + permute. The full convs and the max pools read channels-first, so the layout is switched
        // around them.
        const bool cl = mBe.isCpu();
        ggml_tensor* x = graph.input({F0, L, 1, 1}, xin.data());
        bool is_cl = false; // the layout of x

        // [C,F,T] -> [F,T,C], and back
        auto toCf = [&](ggml_tensor* t) { return is_cl ? ggml_cont(ctx, ggml_permute(ctx, t, 2, 0, 1, 3)) : t; };
        auto toCl = [&](ggml_tensor* t) { return is_cl ? t : ggml_cont(ctx, ggml_permute(ctx, t, 1, 2, 0, 3)); };

        for (const DrumStemLayer& l: w.stem) {
            if (l.kind == 'c') {
                x = ggml_conv_2d_direct(ctx, l.w, toCf(x), 1, 1, 1, 1, 1, 1);
                is_cl = false;

                if (cl) {
                    x = toCl(x);
                    is_cl = true;
                    x = ggml_silu(ctx, ggml_add(ctx, x, l.b));
                } else {
                    x = ggml_silu(ctx, ggml_add(ctx, x, chan(ctx, l.b)));
                }
            } else if (l.kind == 'r') {
                const int64_t C = l.pw_w->ne[0];

                if (cl) {
                    x = toCl(x);
                    is_cl = true;
                    ggml_tensor* d = ggml_conv_2d_dw_direct(ctx,
                                                            ggml_permute(ctx, l.dw_wcl, 3, 2, 0, 1),
                                                            ggml_permute(ctx, x, 2, 0, 1, 3),
                                                            1,
                                                            1,
                                                            1,
                                                            1,
                                                            1,
                                                            1); // CWHN in and out
                    d = ggml_silu(ctx, ggml_add(ctx, ggml_permute(ctx, d, 1, 2, 0, 3), l.dw_b)); // [C, F, T]
                    ggml_tensor* y = linear(ctx, l.pw_w, l.pw_b, ggml_reshape_2d(ctx, d, C, d->ne[1] * d->ne[2]));
                    x = ggml_add(ctx, x, ggml_reshape_4d(ctx, y, C, x->ne[1], x->ne[2], 1));
                } else {
                    ggml_tensor* d = ggml_conv_2d_dw_direct(ctx, l.dw_w, x, 1, 1, 1, 1, 1, 1);
                    d = ggml_silu(ctx, ggml_add(ctx, d, chan(ctx, l.dw_b)));
                    d = ggml_conv_2d_direct(ctx, ggml_reshape_4d(ctx, l.pw_w, 1, 1, C, C), d, 1, 1, 0, 0, 1, 1);
                    x = ggml_add(ctx, x, ggml_add(ctx, d, chan(ctx, l.pw_b)));
                }
            } else {
                x = ggml_pool_2d(ctx, toCf(x), GGML_OP_POOL_MAX, l.pf, l.pt, l.pf, l.pt, 0.0f, 0.0f);
                is_cl = false;
            }
        }

        // BandGRU: a bidirectional GRU across the F bands of every frame (N sequences of F steps). Its input
        // projections for both directions are one matmul here, [2 * 3m, F, N] (b_hr, b_hz pre-added); the recurrence
        // runs on the host.
        ggml_tensor* xcl = toCl(x); // [C, F, N]
        F = static_cast<int>(xcl->ne[1]);
        N = static_cast<int>(xcl->ne[2]);
        ggml_tensor* proj = linear(ctx, w.ih_w, w.ih_b, ggml_reshape_2d(ctx, xcl, xcl->ne[0], xcl->ne[1] * xcl->ne[2]));
        graph.output(proj);
        graph.compute("the drum stem");
        gi = graph.get(proj);
    }

    std::vector<float> y(static_cast<size_t>(N) * mW);
    w.bgru.run(gi.data(), N, F, y.data(), threads);
    return y;
}

std::vector<float>
    DrumNets::embed(Exec& ex, const Net& w, const float* feats, int stride, int T, bool long_path, int threads) const
{
    if (!long_path) {
        return embedChunk(ex, w, feats, stride, 0, T, threads);
    }

    // DrumNet.embed_long: windows of chunk frames with margin frames of context each side
    std::vector<float> out;
    out.reserve(static_cast<size_t>(T / 2) * mW);

    for (int s = 0; s < T; s += mChunk) {
        const int a = std::max(0, s - mMargin), b = std::min(T, s + mChunk + mMargin);
        const auto h = embedChunk(ex, w, feats, stride, a, b, threads);
        const int lo = (s - a) / 2, cnt = (std::min(s + mChunk, T) - s) / 2;
        DTT_CHECK(static_cast<size_t>(lo + cnt) * mW <= h.size(), "embed_long window out of range");
        out.insert(out.end(), h.begin() + static_cast<size_t>(lo) * mW, h.begin() + static_cast<size_t>(lo + cnt) * mW);
    }

    return out;
}

DrumNets::Trunk DrumNets::trunk(Exec& ex, const Net& w, const std::vector<float>& c, int N, int threads) const
{
    const int W = mW;
    Trunk out;

    // conv block, then the GRU block's input projections (its LayerNorm's affine folded in)
    std::vector<float> x1, gi;
    {
        Exec::Graph graph(ex);
        ggml_context* ctx = graph.ctx();
        ggml_tensor* x = graph.input({W, N}, c.data());

        ggml_tensor* k = ggml_permute(ctx, w.tb_dw_w, 3, 2, 0, 1); // [K, 1, 1, W]
        ggml_tensor* xv = ggml_permute(ctx, ggml_reshape_4d(ctx, x, W, N, 1, 1), 2, 0, 1, 3); // CWHN view [N, 1, W, 1]
        ggml_tensor* d = ggml_conv_2d_dw_direct(ctx, k, xv, 1, 1, mTbPad, 0, mTbDil, 1);
        d = ggml_add(ctx, ggml_permute(ctx, d, 1, 2, 0, 3), w.tb_dw_b); // [W, N, 1, 1]
        d = ggml_silu(ctx, d);
        ggml_tensor* y1 = ggml_add(ctx, x, linear(ctx, w.tb_pw_w, w.tb_pw_b, ggml_reshape_2d(ctx, d, W, N)));
        ggml_tensor* proj = linear(ctx, w.gru_ih_w, w.gru_ih_b, ggml_norm(ctx, y1, LN_EPS));

        graph.output(y1);
        graph.output(proj);
        graph.compute("the drum conv block");

        x1 = graph.get(y1);
        gi = graph.get(proj);
    }

    const int H = w.gru.hidden();
    std::vector<float> y(static_cast<size_t>(N) * 2 * H);
    w.gru.runBoth(gi.data(), N, y.data(), threads);

    // GRU block output + residual, song attention, the velocities, the towers' input projections
    std::vector<float> tg;
    {
        Exec::Graph graph(ex);
        ggml_context* ctx = graph.ctx();
        ggml_tensor* xa = graph.input({W, N}, x1.data());
        ggml_tensor* ya = graph.input({2 * H, N}, y.data());
        ggml_tensor* a = ggml_add(ctx, xa, linear(ctx, w.gru_out_w, w.gru_out_b, ya));
        ggml_tensor* qkv = linear(ctx, w.qkv_w, w.qkv_b, ggml_norm(ctx, a, LN_EPS)); // the norm's affine is in qkv
        ggml_tensor* att = songAttention(ctx, qkv, mAttnHeads);
        ggml_tensor* h = ggml_add(ctx, a, linear(ctx, w.o_w, w.o_b, att));
        ggml_tensor* vel = ggml_sigmoid(ctx, linear(ctx, w.vel_w, w.vel_b, h));
        ggml_tensor* proj = linear(ctx, w.tw_ih_w, w.tw_ih_b, h);

        for (ggml_tensor* o: {h, vel, proj}) {
            graph.output(o);
        }

        graph.compute("the drum trunk");
        out.h = graph.get(h);
        out.vel = graph.get(vel);
        tg = graph.get(proj);
    }

    // family towers: one bidirectional GRU each over the whole song
    const int nt = static_cast<int>(w.towers.size()), th = w.towers.front().hidden();
    const int tstride = static_cast<int>(tg.size() / N), ostride = nt * 2 * th;
    DTT_CHECK(tstride == nt * 6 * th, "tower projections: %d columns for %d towers of %d", tstride, nt, th);
    std::vector<float> tout(static_cast<size_t>(N) * ostride);
    parallelFor(2 * nt, threads, [&](int job) {
        const int g = job / 2, dir = job % 2;
        w.towers[g].run(
            dir, tg.data() + g * 6 * th + dir * 3 * th, tstride, N, tout.data() + g * 2 * th + dir * th, ostride);
    });

    // the heads: every key from [the towers' outputs | h]
    {
        Exec::Graph graph(ex);
        ggml_context* ctx = graph.ctx();
        ggml_tensor* in =
            ggml_concat(ctx, graph.input({ostride, N}, tout.data()), graph.input({W, N}, out.h.data()), 0);
        ggml_tensor* z =
            linear(ctx, graph.input({ostride + W, mK}, w.heads_w.data()), graph.input({mK}, w.heads_b.data()), in);
        ggml_tensor* drum = ggml_sigmoid(ctx, z);
        graph.output(z);
        graph.output(drum);
        graph.compute("the drum heads");
        out.z = graph.get(z);
        out.drum = graph.get(drum);
    }

    return out;
}

ggml_tensor* DrumNets::cqConv(ggml_context* ctx, const Expert& w, int i, ggml_tensor* x) const
{
    // (pad, stride) per conv along (F, T): c1 (5, 7) pad (2, 3); c2 (3, 5) stride (2, 1) pad (1, 2);
    // c3 (3, 5) pad (1, 2)
    static const int s1[3] = {1, 2, 1}, pf[3] = {3, 2, 2}, pt[3] = {2, 1, 1};
    x = ggml_conv_2d_direct(ctx, w.c_w[i], x, 1, s1[i], pf[i], pt[i], 1, 1);
    return ggml_add(ctx, x, chan(ctx, w.c_b[i]));
}

ggml_tensor* DrumNets::cqProj(ggml_context* ctx, const Expert& w, ggml_tensor* z3) const
{
    // (B, C, T, F) -> (B, T, C * F): per frame, index c * F + f
    ggml_tensor* pz = ggml_cont(ctx, ggml_permute(ctx, z3, 0, 2, 1, 3)); // [F, C, N]
    return ggml_silu(ctx, linear(ctx, w.proj_w, w.proj_b, ggml_reshape_2d(ctx, pz, pz->ne[0] * pz->ne[1], pz->ne[2])));
}

std::vector<float> DrumNets::cqChunked(Exec& ex, const Expert& w, const float* cqin, int T) const
{
    // The cq branch in windows of mCqChunk output frames, so the compute buffer does not grow with the song. Its three
    // GroupNorms take statistics over the whole song: pass p (0..2) runs every window up to layer p's conv and sums
    // its output (per channel, over the window's own frames only), with the earlier layers normalised by the statistics
    // of the earlier passes; pass 3 runs the whole branch. Each window carries HALO feature frames of context each side
    // (more than the three convs' reach, 2 + 2 + 2 frames): only the windows' own frames are kept or counted.
    constexpr int HALO = 16; // feature frames, even (the stride-2 conv keeps its global phase)
    constexpr int GROUPS = 4; // nn.GroupNorm(4, .)
    const int N = T / 2, Fq = mNCq, U = mCqChunk;
    const size_t plane = static_cast<size_t>(T) * Fq;
    std::vector<float> sc[3], sh[3]; // per channel: y * sc + sh = GroupNorm(y) with its affine
    std::vector<float> out, ones(static_cast<size_t>(Fq), 1.0f);

    for (int pass = 0; pass <= 3; pass++) {
        const int C = pass < 3 ? static_cast<int>(w.c_b[pass]->ne[0]) : 0;
        std::vector<double> s1(C, 0.0), s2(C, 0.0);

        for (int u0 = 0; u0 < N; u0 += U) {
            const int u1 = std::min(N, u0 + U);
            const int fa = std::max(0, 2 * u0 - HALO), fb = std::min(T, 2 * u1 + HALO), L = fb - fa;
            std::vector<float> xin(static_cast<size_t>(3) * L * Fq);

            for (int ch = 0; ch < 3; ch++) {
                std::copy_n(cqin + ch * plane + static_cast<size_t>(fa) * Fq,
                            static_cast<size_t>(L) * Fq,
                            xin.data() + static_cast<size_t>(ch) * L * Fq);
            }

            Exec::Graph graph(ex);
            ggml_context* ctx = graph.ctx();
            ggml_tensor* x = graph.input({Fq, L, 3, 1}, xin.data());
            ggml_tensor* onest = nullptr;
            ggml_tensor* z2 = nullptr;
            ggml_tensor* rs = nullptr;
            ggml_tensor* rs2 = nullptr;

            for (int i = 0; i <= std::min(pass, 2); i++) {
                x = cqConv(ctx, w, i, x);

                if (i == pass) {
                    // statistics: sums over the 120 bands of y and y^2, per (frame, channel)
                    auto bandSums = [&](ggml_tensor* t) {
                        t = ggml_reshape_2d(ctx, t, Fq, t->ne[1] * t->ne[2]);

                        if (!mBe.isCpu()) {
                            return ggml_sum_rows(ctx, t); // [1, frames * C], exact f32 on the GPU
                        }

                        if (onest == nullptr) {
                            onest = graph.input({Fq}, ones.data());
                        }

                        ggml_tensor* y = ggml_mul_mat(ctx, t, onest); // SUM_ROWS is one task on the CPU backend
                        accF32(y);
                        return y;
                    };

                    rs = bandSums(x);
                    rs2 = bandSums(ggml_mul(ctx, x, x));
                    break;
                }

                const int Ci = static_cast<int>(x->ne[2]);
                ggml_tensor* a = graph.input({1, 1, Ci, 1}, sc[i].data());
                ggml_tensor* b = graph.input({1, 1, Ci, 1}, sh[i].data());
                x = ggml_silu(ctx, ggml_add(ctx, ggml_mul(ctx, x, a), b));

                if (i == 1) {
                    z2 = x;
                }
            }

            if (pass < 3) {
                graph.output(rs);
                graph.output(rs2);
                graph.compute("the drum cq branch statistics");
                const auto r1 = graph.get(rs), r2 = graph.get(rs2);

                // the window's own frames: feature frames [2 u0, 2 u1) for layer 0,
                // frames [u0, u1) at half rate after it
                const int frames = static_cast<int>(r1.size() / C);
                const int k0 = pass == 0 ? 2 * u0 - fa : u0 - fa / 2, k1 = pass == 0 ? 2 * u1 - fa : u1 - fa / 2;
                DTT_CHECK(k0 >= 0 && k1 <= frames, "cq window bookkeeping");

                for (int c = 0; c < C; c++) {
                    for (int k = k0; k < k1; k++) {
                        s1[c] += r1[static_cast<size_t>(c) * frames + k];
                        s2[c] += r2[static_cast<size_t>(c) * frames + k];
                    }
                }
            } else {
                x = ggml_add(ctx, x, z2);
                ggml_tensor* cqo = cqProj(ctx, w, x); // [D, window frames]
                graph.output(cqo);
                graph.compute("the drum cq branch");
                const auto o = graph.get(cqo);
                const int D = static_cast<int>(cqo->ne[0]);

                if (out.empty()) {
                    out.resize(static_cast<size_t>(N) * D);
                }

                const int k0 = u0 - fa / 2;
                std::copy_n(o.data() + static_cast<size_t>(k0) * D,
                            static_cast<size_t>(u1 - u0) * D,
                            out.data() + static_cast<size_t>(u0) * D);
            }
        }

        if (pass < 3) {
            // GroupNorm(4, C): mean and variance per group over its channels and every (frame, band); then the affine
            const std::vector<float>&gamma = w.n_w_host[pass], &beta = w.n_b_host[pass];
            const int k = C / GROUPS;
            const double n = static_cast<double>(pass == 0 ? T : N) * Fq * k;
            sc[pass].resize(C);
            sh[pass].resize(C);

            for (int g = 0; g < GROUPS; g++) {
                double m1 = 0, m2 = 0;

                for (int c = g * k; c < (g + 1) * k; c++) {
                    m1 += s1[c];
                    m2 += s2[c];
                }

                const double mean = m1 / n, var = std::max(0.0, m2 / n - mean * mean);
                const double rstd = 1.0 / std::sqrt(var + GN_EPS);

                for (int c = g * k; c < (g + 1) * k; c++) {
                    sc[pass][c] = static_cast<float>(gamma[c] * rstd);
                    sh[pass][c] = static_cast<float>(beta[c] - mean * gamma[c] * rstd);
                }
            }
        }
    }

    return out;
}

DrumNets::ExpertOut DrumNets::expert(Exec& ex, const Expert& w, const float* feats, int T, int threads) const
{
    const int stride = mNMel + mNCq, N = T / 2, K = mK;
    const bool long_path = T > mChunk + 2 * mMargin;
    const auto c = embed(ex, w.base, feats, stride, T, long_path, threads);
    Trunk base = trunk(ex, w.base, c, N, threads);

    // CQBranch input: level-free (minus the mean over the whole song, / 4),
    // stacked with itself shifted up 14 and 24 bands
    const int Fq = mNCq;
    std::vector<float> cqin(static_cast<size_t>(3) * T * Fq);
    {
        double sum = 0.0;

        for (int t = 0; t < T; t++) {
            const float* r = feats + static_cast<size_t>(t) * stride + mNMel;

            for (int f = 0; f < Fq; f++) {
                sum += r[f];
            }
        }

        const float mean = static_cast<float>(sum) / static_cast<float>(static_cast<int64_t>(T) * Fq);
        float lo = INFINITY;

        for (int t = 0; t < T; t++) {
            const float* r = feats + static_cast<size_t>(t) * stride + mNMel;
            float* o = cqin.data() + static_cast<size_t>(t) * Fq;

            for (int f = 0; f < Fq; f++) {
                o[f] = (r[f] - mean) / 4.0f;
                lo = std::min(lo, o[f]);
            }
        }

        const size_t plane = static_cast<size_t>(T) * Fq;

        for (int s = 1; s <= 2; s++) {
            const int k = s == 1 ? 14 : 24;

            for (int t = 0; t < T; t++) {
                const float* src = cqin.data() + static_cast<size_t>(t) * Fq;
                float* o = cqin.data() + s * plane + static_cast<size_t>(t) * Fq;

                for (int f = 0; f < Fq; f++) {
                    o[f] = f + k < Fq ? src[f + k] : lo;
                }
            }
        }
    }

    std::vector<float> cq, gi1;
    const bool chunked = mCqChunk > 0 && N > mCqChunk + mCqChunk / 2;

    if (chunked) {
        cq = cqChunked(ex, w, cqin.data(), T);
    } else {
        std::vector<float> ones;
        Exec::Graph graph(ex);
        ggml_context* ctx = graph.ctx();
        ggml_tensor* x = graph.input({Fq, T, 3, 1}, cqin.data());
        ggml_tensor* ones_t = nullptr;

        if (mBe.isCpu()) {
            ones.assign(static_cast<size_t>(std::max(T, Fq)), 1.0f);
            ones_t = graph.input({static_cast<int64_t>(ones.size())}, ones.data());
        }

        ggml_tensor* z2 = nullptr;

        for (int i = 0; i < 3; i++) {
            x = cqConv(ctx, w, i, x);
            x = ggml_silu(ctx, groupNorm(ctx, x, 4, GN_EPS, w.n_w[i], w.n_b[i], ones_t));

            if (i == 1) {
                z2 = x;
            }
        }

        x = ggml_add(ctx, x, z2); // [F, N, C, 1]
        DTT_CHECK(x->ne[1] == N, "cq branch frames %lld != %d", static_cast<long long>(x->ne[1]), N);
        ggml_tensor* cqo = cqProj(ctx, w, x);
        graph.output(cqo);
        graph.compute("the drum cq branch");
        cq = graph.get(cqo);
    }

    {
        // the adapter's input (the base model's h and drum probabilities, the cq branch) and the first GRU layer's
        // input projections
        Exec::Graph graph(ex);
        ggml_context* ctx = graph.ctx();
        ggml_tensor* cqo = graph.input({static_cast<int64_t>(cq.size() / N), N}, cq.data());
        ggml_tensor* h0 = graph.input({mW, N}, base.h.data());
        ggml_tensor* drum0 = graph.input({K, N}, base.drum.data());
        ggml_tensor* in = ggml_concat(ctx, ggml_concat(ctx, h0, cqo, 0), drum0, 0);
        ggml_tensor* at = ggml_silu(ctx, linear(ctx, w.inp_w, w.inp_b, in));
        ggml_tensor* proj = linear(ctx, w.rnn_ih_w[0], w.rnn_ih_b[0], at);
        graph.output(proj);
        graph.compute("the drum adapter input");
        gi1 = graph.get(proj);
    }

    // the adapter's 2-layer bidirectional GRU: recurrences on the host, the second layer's projections in a graph
    const int Hr = w.rnn[0].hidden();
    std::vector<float> r(static_cast<size_t>(N) * 2 * Hr);
    w.rnn[0].runBoth(gi1.data(), N, r.data(), threads);

    for (size_t l = 1; l < w.rnn.size(); l++) {
        std::vector<float> gi;
        {
            Exec::Graph graph(ex);
            ggml_tensor* proj = linear(graph.ctx(), w.rnn_ih_w[l], w.rnn_ih_b[l], graph.input({2 * Hr, N}, r.data()));
            graph.output(proj);
            graph.compute("the drum adapter GRU projections");
            gi = graph.get(proj);
        }

        std::vector<float> out(static_cast<size_t>(N) * 2 * w.rnn[l].hidden());
        w.rnn[l].runBoth(gi.data(), N, out.data(), threads);
        r.swap(out);
    }

    // self-attention over the whole song and LayerNorm; then the drum probabilities (the base model's logits + the
    // adapter's), the timpani's, and the router
    ExpertOut out;
    {
        Exec::Graph graph(ex);
        ggml_context* ctx = graph.ctx();
        const int64_t D = 2 * Hr;
        ggml_tensor* x = graph.input({D, N}, r.data());
        ggml_tensor* z0 = graph.input({K, N}, base.z.data());
        ggml_tensor* qkv = linear(ctx, w.qkv_w, w.qkv_b, x);
        ggml_tensor* att = ggml_add(ctx, x, linear(ctx, w.ao_w, w.ao_b, songAttention(ctx, qkv, mExHeads)));
        ggml_tensor* ln = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, att, LN_EPS), w.ln_w), w.ln_b);
        ggml_tensor* drum = ggml_sigmoid(ctx, ggml_add(ctx, z0, linear(ctx, w.delta_w, w.delta_b, ln)));
        ggml_tensor* timp = ggml_sigmoid(ctx, linear(ctx, w.timp_w, w.timp_b, ln));

        // the router: a gate on the LayerNorm output's mean over the whole recording
        ggml_tensor* mean = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, ln))); // [1, D]
        mean = ggml_scale(ctx, ggml_reshape_2d(ctx, mean, D, 1), 1.0f / static_cast<float>(N));
        ggml_tensor* gate = ggml_silu(ctx, linear(ctx, w.gate0_w, w.gate0_b, mean));
        ggml_tensor* router = ggml_sigmoid(ctx, linear(ctx, w.gate2_w, w.gate2_b, gate));

        for (ggml_tensor* t: {drum, timp, router}) {
            graph.output(t);
        }

        graph.compute("the drum adapter");
        out.drum = graph.get(drum);
        out.timp = graph.get(timp);
        out.router = graph.get(router).front();
    }

    out.vel = std::move(base.vel);
    return out;
}

DrumProbs DrumNets::run(const float* feats, int T, bool all_models) const
{
    Exec ex(mBe);
    return run(ex, feats, T, all_models);
}

void DrumNets::checkOps() const
{
    // Every model over 2 s of silence, then the cq branch as a long song has it. Short, because the recurrences do run:
    // a limit on the size of a tensor shows in the transcriber's check, whose tensors are larger than a stem window's.
    constexpr int T = 200;
    const std::vector<float> silence(static_cast<size_t>(T) * std::max(mNMel + mNCq, 3 * mNCq), 0.0f);
    Exec ex(mBe, Exec::Mode::Check);
    run(ex, silence.data(), T, true);

    if (mCqChunk > 0) {
        cqChunked(ex, *mExperts.front(), silence.data(), T);
    }
}

DrumProbs DrumNets::run(Exec& ex, const float* feats, int T0, bool all_models) const
{
    const int T = T0 / 2 * 2, N = T / 2, K = mK, KT = mKT;
    const int stride = mNMel + mNCq;
    DrumProbs P;
    P.N = N;
    P.K = K;
    P.KT = KT;

    // the experts (always: the router needs them). On a GPU they run side by side, taking turns on the backend, so one
    // expert's host GRUs overlap the others' graphs. On the CPU backend the graphs use every thread and ggml's spinning
    // workers degrade badly next to busy threads: one after the other.
    const int n_ex = static_cast<int>(mExperts.size());
    const int side_by_side = mBe.isCpu() ? 1 : std::min(n_ex, mBe.threads());
    const int threads_each = mBe.threads() / side_by_side;
    std::vector<ExpertOut> outs(n_ex);
    parallelFor(n_ex, side_by_side, [&](int i) { outs[i] = expert(ex, *mExperts[i], feats, T, threads_each); });

    // probabilities(): the mean over the experts
    P.drum.assign(static_cast<size_t>(N) * K, 0.0f);
    P.timpani.assign(static_cast<size_t>(N) * KT, 0.0f);
    P.vel.assign(static_cast<size_t>(N) * K, 0.0f);
    auto addMean = [&](std::vector<float>& mean, const std::vector<float>& one) {
        for (size_t j = 0; j < mean.size(); j++) {
            mean[j] += one[j] / static_cast<float>(n_ex);
        }
    };

    for (const ExpertOut& o: outs) {
        P.routers.push_back(static_cast<double>(o.router));
        addMean(P.drum, o.drum);
        addMean(P.timpani, o.timp);
        addMean(P.vel, o.vel);
    }

    P.router = std::accumulate(P.routers.begin(), P.routers.end(), 0.0) / n_ex;

    // the drum-kit model
    if (all_models || P.router < static_cast<double>(mThRouter)) {
        const auto c = embed(ex, *mKit, feats, stride, T, T > mKitLongAbove, mBe.threads());
        Trunk kit = trunk(ex, *mKit, c, N, mBe.threads());
        P.kit = std::move(kit.drum);
        P.kit_vel = std::move(kit.vel);
    }

    return P;
}

} // namespace dtt
