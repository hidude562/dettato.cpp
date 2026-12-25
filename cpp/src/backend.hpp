#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

#include <ggml-cpp.h>
#include <ggml_static/device.hpp>

#include "common.hpp"

namespace dtt
{

/**
 * CPU threads when the caller did not choose: the performance cores on a Mac, elsewhere half the logical CPUs (about
 * the physical cores where there is hyper-threading). Not all of them: ggml's threads wait for each other at every
 * graph node, so a core that is slow or busy holds all of them back, and a plugin's host needs cores of its own.
 */
int defaultThreadCount();

/** The one ggml backend every network of a pipeline runs on. */
class Backend
{
public:
    /**
     * @param device An index into ggs::availableDevices().
     * @param n_threads CPU threads; 0 picks defaultThreadCount().
     */
    Backend(size_t device, int n_threads);

    /**
     * As a command line names it: "cpu", "gpu" (Auto's GPU, else an error), "auto" (that GPU, else the CPU), an
     * index.
     */
    Backend(const std::string& device, int n_threads);

    /** @return Another backend on the same GPU: a ggml backend runs one graph at a time. */
    std::unique_ptr<Backend> second() const;

    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    ggml_backend_t get() const { return mBackend.get(); }
    bool isCpu() const { return mIsCpu; }

    /** The thread count of the pipeline: of the CPU backend, and the most any stage of the host code starts. */
    int threads() const { return mThreads; }

    const std::string& name() const { return mName; }
    const ggs::Device& device() const { return mDevice; }

    /** Compute a graph; throws on failure, and Error::Cancelled when the check of setCancel() stopped it. */
    void compute(struct ggml_cgraph* graph) const;

    /**
     * A check polled before every graph, and by the CPU backend at every graph node as well (a window of the
     * transcriber takes seconds there; a GPU graph a fraction of one); empty to clear it.
     */
    void setCancel(std::function<bool()> should_cancel) { mCancel = std::move(should_cancel); }

    /** Throws Error::Cancelled when the check of setCancel() says stop; for host work between graphs. */
    void throwIfCancelled() const { DTT_REQUIRE(Error::Cancelled, !mCancel || !mCancel(), "cancelled"); }

    /** @return The first op of the graph the backend cannot run, as "OP (types)", or empty. */
    std::string firstUnsupportedOp(struct ggml_cgraph* graph) const;

    /** Throws Error::DeviceUnavailable when the backend cannot run an op of the graph. what names the network. */
    void requireSupported(struct ggml_cgraph* graph, const char* what) const;

private:
    Backend(ggml_backend_t backend, ggs::Device device, int n_threads);

    ggml_backend_ptr mBackend;
    ggs::Device mDevice;
    std::function<bool()> mCancel;
    bool mIsCpu = true;
    int mThreads = 1;
    std::string mName;
};

} // namespace dtt
