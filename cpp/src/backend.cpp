#include "backend.hpp"

#include <algorithm>
#include <cctype>
#include <thread>
#include <utility>

#include <ggml-cpu.h>
#include <ggml_static/backend.hpp>

#include "common.hpp"

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace dtt
{

int defaultThreadCount()
{
#if defined(__APPLE__)
    int performance_cores = 0; // absent on an Intel Mac, which has hyper-threading
    size_t size = sizeof(performance_cores);

    if (sysctlbyname("hw.perflevel0.physicalcpu", &performance_cores, &size, nullptr, 0) == 0
        && performance_cores > 0) {
        return performance_cores;
    }
#endif
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency() / 2));
}

namespace
{
    /** Runs f, turning what ggml-static throws into a Failure. */
    template <typename Function>
    auto withDeviceErrors(const Function& f)
    {
        try {
            return f();
        } catch (const ggs::Exception& e) {
            switch (e.error()) {
                case ggs::Error::DeviceUnavailable:
                    throw Failure(Error::DeviceUnavailable, e.what());
                case ggs::Error::OutOfMemory:
                    throw Failure(Error::OutOfMemory, e.what());
                case ggs::Error::UnsupportedCpu:
                    throw Failure(Error::UnsupportedCpu, e.what());
            }

            throw;
        }
    }

    size_t parseDevice(const std::string& device)
    {
        const std::vector<ggs::Device> devices = ggs::availableDevices();

        if (!device.empty()
            && std::all_of(device.begin(), device.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            return std::stoul(device);
        }

        if (device == "cpu") {
            return devices.size() - 1;
        }

        DTT_REQUIRE(Error::DeviceUnavailable,
                    device == "gpu" || device == "auto",
                    "unknown device '%s' (cpu, gpu, auto or an index)",
                    device.c_str());
        const size_t i = ggs::autoDevice(devices);
        DTT_REQUIRE(Error::DeviceUnavailable, device == "auto" || devices[i].backend != "CPU", "no GPU device");
        return i;
    }
} // namespace

Backend::Backend(size_t device, int n_threads)
    : Backend(nullptr, {}, n_threads)
{
    // The networks check their own graphs (requireSupported), once the checkpoint is loaded.
    ggs::InitialisedBackend initialised = withDeviceErrors([&] { return ggs::initBackend(device, {}); });
    mBackend.reset(initialised.backend);
    mDevice = std::move(initialised.device);
    mIsCpu = mDevice.backend == "CPU";

    if (!mIsCpu) {
        mName = mDevice.name + " (" + mDevice.backend + ")";
        return;
    }

    mName = format("CPU (%d threads)", mThreads);
    ggml_backend_cpu_set_n_threads(mBackend.get(), mThreads);
    ggml_backend_cpu_set_abort_callback(
        mBackend.get(),
        [](void* self) {
            const auto& f = static_cast<Backend*>(self)->mCancel;
            return f && f();
        },
        this);
}

Backend::Backend(const std::string& device, int n_threads)
    : Backend(parseDevice(device), n_threads)
{
}

Backend::Backend(ggml_backend_t backend, ggs::Device device, int n_threads)
    : mBackend(backend)
    , mDevice(std::move(device))
    , mIsCpu(false)
    , mThreads(n_threads > 0 ? n_threads : defaultThreadCount())
    , mName(mDevice.name + " (" + mDevice.backend + ")")
{
}

std::unique_ptr<Backend> Backend::second() const
{
    DTT_CHECK(!mIsCpu, "a second backend on the CPU");
    ggml_backend_t backend = withDeviceErrors([&] { return ggs::initSecondBackend(mBackend.get()); });
    return std::unique_ptr<Backend>(new Backend(backend, mDevice, mThreads));
}

void Backend::compute(ggml_cgraph* graph) const
{
    throwIfCancelled();
    const ggml_status st = ggml_backend_graph_compute(mBackend.get(), graph);

    DTT_REQUIRE(Error::Cancelled, st != GGML_STATUS_ABORTED, "cancelled");
    DTT_REQUIRE(Error::OutOfMemory, st != GGML_STATUS_ALLOC_FAILED, "%s ran out of memory in a graph", mName.c_str());
    DTT_CHECK(st == GGML_STATUS_SUCCESS, "graph compute failed (status %d)", static_cast<int>(st));
}

void Backend::requireSupported(ggml_cgraph* graph, const char* what) const
{
    const std::string bad = firstUnsupportedOp(graph);
    DTT_REQUIRE(Error::DeviceUnavailable, bad.empty(), "%s cannot run %s: %s", mName.c_str(), what, bad.c_str());
}

std::string Backend::firstUnsupportedOp(ggml_cgraph* graph) const
{
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        ggml_tensor* t = ggml_graph_node(graph, i);

        if (!ggml_backend_supports_op(mBackend.get(), t)) {
            // the op, then each tensor's type and shape (ne, fastest first), marked when it is not contiguous
            auto desc = [](const ggml_tensor* x) {
                return format("%s [%lld, %lld, %lld, %lld]%s",
                              ggml_type_name(x->type),
                              static_cast<long long>(x->ne[0]),
                              static_cast<long long>(x->ne[1]),
                              static_cast<long long>(x->ne[2]),
                              static_cast<long long>(x->ne[3]),
                              ggml_is_contiguous(x) ? "" : " non-contiguous");
            };

            std::string s = std::string(ggml_op_desc(t)) + " " + t->name + ": " + desc(t);

            for (int j = 0; j < GGML_MAX_SRC && t->src[j] != nullptr; j++) {
                s += std::string(j == 0 ? " <- " : ", ") + desc(t->src[j]);
            }

            return s;
        }
    }

    return {};
}

} // namespace dtt
