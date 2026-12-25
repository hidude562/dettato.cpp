#pragma once

#include <string>
#include <vector>

#include <ggml-cpp.h>

namespace dtt
{

class Backend;

/** Accumulate this matmul or flash-attention result in float32. */
void accF32(ggml_tensor* t);

/**
 * A ggml graph built once and computed many times: one context for the node metadata, one compute buffer from the
 * graph allocator. Typical use:
 *
 *     StaticGraph g(be, 8192);
 *     ggml_tensor* x = g.input(GGML_TYPE_F32, {D, N});
 *     ggml_tensor* y = linear(g.ctx(), w, b, x);
 *     g.output(y, "y");
 *     g.checkOps("the evidence repairer");
 *     g.allocate("the evidence repairer");
 *     ... ggml_backend_tensor_set(x, ...); g.compute(); ggml_backend_tensor_get(y, ...);
 *
 * Inputs are re-set before every compute (the allocator may reuse their memory once the graph has consumed them).
 *
 * Graphs that are built, computed once and dropped, one after another, can share an allocator, and so a compute
 * buffer that only grows: pass it as `shared` (null in it: allocate() makes one).
 */
class StaticGraph
{
public:
    StaticGraph(const Backend& be, int max_nodes, ggml_gallocr_ptr* shared = nullptr);
    StaticGraph(const StaticGraph&) = delete;
    StaticGraph& operator=(const StaticGraph&) = delete;

    ggml_context* ctx() const { return mCtx.get(); }
    ggml_cgraph* graph() const { return mGraph; }

    /** A new input tensor, ne fastest first (1-4 dims). */
    ggml_tensor* input(ggml_type type, std::vector<int64_t> ne, const char* name = nullptr);

    /** Marks a result to keep and read back; adds it (and what it depends on) to the graph. */
    void output(ggml_tensor* t, const char* name = nullptr);

    /** Adds a tensor to the graph without marking it as an output (e.g. a set_rows chain). */
    void expand(ggml_tensor* t);

    /** Throws Error::DeviceUnavailable when the backend cannot run the graph. what names the network in the error. */
    void checkOps(const char* what) const;

    /** Allocates the compute buffer, or throws Error::OutOfMemory. Needed before the inputs are set. */
    void allocate(const char* what);
    void compute() const;

private:
    const Backend& mBe;
    ggml_context_ptr mCtx;
    ggml_cgraph* mGraph = nullptr;
    ggml_gallocr_ptr mOwnAlloc;
    ggml_gallocr_ptr& mAlloc; // mOwnAlloc, or the shared one
};

/** y = w x + b with f32 accumulation (b may be null). w ne [K, M], x ne [K, N, ...]. */
ggml_tensor* linear(ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x);

/** Reads a contiguous f32 tensor into a float vector. */
void readTensor(ggml_tensor* t, std::vector<float>& out);

} // namespace dtt
