#include "graph.hpp"

#include <algorithm>

#include "backend.hpp"
#include "common.hpp"

namespace dtt
{

void accF32(ggml_tensor* t)
{
    DTT_CHECK(ggml_prec_set_acc(t, GGML_PREC_F32), "%s takes no accumulation precision", ggml_op_desc(t));
}

StaticGraph::StaticGraph(const Backend& be, int max_nodes, ggml_gallocr_ptr* shared)
    : mBe(be)
    , mAlloc(shared != nullptr ? *shared : mOwnAlloc)
{
    ggml_init_params ip = {ggml_tensor_overhead() * static_cast<size_t>(max_nodes) * 4
                               + ggml_graph_overhead_custom(max_nodes, false),
                           nullptr,
                           true};
    mCtx.reset(ggml_init(ip));
    DTT_REQUIRE(Error::OutOfMemory, mCtx != nullptr, "ggml_init failed");
    mGraph = ggml_new_graph_custom(mCtx.get(), max_nodes, false);
}

ggml_tensor* StaticGraph::input(ggml_type type, std::vector<int64_t> ne, const char* name)
{
    DTT_CHECK(!ne.empty() && ne.size() <= 4, "input needs 1-4 dims");
    ggml_tensor* t = ggml_new_tensor(mCtx.get(), type, static_cast<int>(ne.size()), ne.data());

    if (name != nullptr) {
        ggml_set_name(t, name);
    }

    ggml_set_input(t);
    return t;
}

void StaticGraph::output(ggml_tensor* t, const char* name)
{
    if (name != nullptr) {
        ggml_set_name(t, name);
    }

    ggml_set_output(t);
    ggml_build_forward_expand(mGraph, t);
}

void StaticGraph::expand(ggml_tensor* t)
{
    ggml_build_forward_expand(mGraph, t);
}

void StaticGraph::checkOps(const char* what) const
{
    mBe.requireSupported(mGraph, what);
}

void StaticGraph::allocate(const char* what)
{
    if (!mAlloc) {
        mAlloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(mBe.get())));
    }

    if (!ggml_gallocr_alloc_graph(mAlloc.get(), mGraph)) {
        // a failed reserve leaves the allocator with no buffer but the failed graph's assignments: a later graph that
        // fits them would be placed in a null buffer. The next graph starts with a fresh allocator.
        mAlloc.reset();
        throw Failure(Error::OutOfMemory,
                      format("cannot allocate the compute buffer of %s on %s", what, mBe.name().c_str()));
    }
}

void StaticGraph::compute() const
{
    mBe.compute(mGraph);
}

ggml_tensor* linear(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x)
{
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    accF32(y);
    return b != nullptr ? ggml_add(ctx, y, b) : y;
}

void readTensor(ggml_tensor* t, std::vector<float>& out)
{
    DTT_CHECK(t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t),
              "readTensor needs a contiguous f32 tensor");
    out.resize(static_cast<size_t>(ggml_nelements(t)));

    // in pieces: a GPU backend stages every read in a host buffer as large as the read and keeps it (ggml-vulkan), and
    // a tap of a batch of the transcriber's windows is ~200 MB
    constexpr size_t PIECE = size_t {16} << 20;
    const size_t n = ggml_nbytes(t);

    for (size_t o = 0; o < n; o += PIECE) {
        ggml_backend_tensor_get(t, reinterpret_cast<char*>(out.data()) + o, o, std::min(PIECE, n - o));
    }
}

} // namespace dtt
