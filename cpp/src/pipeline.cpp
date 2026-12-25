#include "dettato/dettato.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <atomic>
#include <future>
#include <mutex>
#include <string>
#include <tuple>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "backend.hpp"
#include "common.hpp"
#include "drums/drums.hpp"
#include "dsp/resample.hpp"
#include "evidence/evidence.hpp"
#include "grouper/grouper.hpp"
#include "log.hpp"
#include "model_file.hpp"
#include "transcriber/transcriber.hpp"

namespace dtt
{

namespace
{
    /**
     * Hands freed heap memory back to the system. glibc keeps what short-lived worker threads freed in per-thread
     * arenas, so without this the process grows with every call (measured: 0.8 -> 2.0 GB over 16 calls; flat with it).
     * Other allocators need nothing.
     */
    void trimHeap()
    {
#if defined(__GLIBC__)
        malloc_trim(0);
#endif
    }

    struct HeapTrim {
        ~HeapTrim() { trimHeap(); }
    };

    constexpr double MIN_END_S = 0.03; // every pitched note lasts at least 30 ms before grouping
    constexpr double DRUM_MIN_RATE = 40000.0; // the drum model reads the 7.8-20 kHz band

    // typical share of the run time, for the overall progress
    constexpr float W_TRANSCRIBE = 0.74f, W_REPAIR = 0.02f, W_GROUP = 0.22f, W_DRUMS = 0.02f;
} // namespace

namespace
{
    void appendTracks(Transcription& out, const std::vector<GroupTrack>& tracks)
    {
        for (const GroupTrack& t: tracks) {
            const int ti = static_cast<int>(out.tracks.size());
            std::string name = t.instrument;
            std::replace(name.begin(), name.end(), '_', ' ');
            out.tracks.push_back({name, t.program, false});

            for (const auto& n: t.notes) {
                out.notes.push_back({n[0], n[1], static_cast<int>(n[2]), static_cast<int>(n[3]), ti});
            }
        }
    }

    struct CaughtError {
        Error error;
        std::string reason;
    };

    /** What the exception being handled comes to for the caller. Only for use in a catch block. */
    CaughtError caughtError()
    {
        try {
            throw;
        } catch (const Failure& e) {
            return {e.error, e.what()};
        } catch (const std::bad_alloc&) {
            return {Error::OutOfMemory, "the host's memory is exhausted"};
        } catch (const std::exception& e) {
            return {Error::Internal, e.what()};
        } catch (...) {
            return {Error::Internal, "unknown exception"};
        }
    }

    /** The same, logged: for the catch block of an API call. */
    CaughtError failed(const char* call)
    {
        CaughtError caught = caughtError();

        if (caught.error != Error::Cancelled) {
            logMessage(LogLevel::Error,
                       format("%s failed (%s): %s", call, describe(caught.error), caught.reason.c_str()));
        }

        return caught;
    }

    /**
     * Whether the CPU may load what a GPU could not: when the GPU did not start, lacks an op or has no room. Any other
     * failure is reported.
     */
    bool mayLoadOnCpu(Error gpu_error)
    {
        return gpu_error == Error::DeviceUnavailable || gpu_error == Error::OutOfMemory;
    }
} // namespace

/** Its members throw; load() and transcribe() turn what they throw into an Error. */
struct Pipeline::Impl {
    Impl(const std::string& path, size_t device, const LoadOptions& options);

    Transcription transcribe(std::span<const float> mono, double sample_rate, const TranscribeOptions& o);

    std::unique_ptr<Backend> be;

    // on a GPU the drum model runs alongside the transcriber, on its own backend instance
    std::unique_ptr<Backend> be_drums;
    std::unique_ptr<ModelFile> mf;
    std::unique_ptr<Transcriber> tr;
    std::unique_ptr<EvidenceRepairer> rep;
    std::unique_ptr<Grouper> gr;
    std::unique_ptr<DrumTranscriber> dr;
    std::string error;

    /**
     * The transcriber. transcribe() drops it after its last use and the next call builds it again: a network's compute
     * buffer is host memory on the CPU (~0.5 GB here), which the stages after it would otherwise carry.
     */
    Transcriber& transcriber()
    {
        if (!tr) {
            // windows per network call: every size gives the same notes. The host buffers grow with it (the compute
            // buffer on the CPU, the taps read back from a GPU);
            // 2 is as fast as more on a GPU, 1 is the fastest on the CPU
            tr = std::make_unique<Transcriber>(*mf, *be, be->isCpu() ? 1 : 2, LaneNet::Taps {true, true});
        }

        return *tr;
    }
};

Pipeline::Pipeline(std::unique_ptr<Impl> impl)
    : mImpl(std::move(impl))
{
}

Pipeline::Pipeline(Pipeline&&) noexcept = default;
Pipeline& Pipeline::operator=(Pipeline&&) noexcept = default;
Pipeline::~Pipeline() = default;

const ggs::Device& Pipeline::device() const
{
    return mImpl->be->device();
}

const std::string& Pipeline::lastErrorMessage() const
{
    return mImpl->error;
}

Pipeline::Impl::Impl(const std::string& path, size_t device, const LoadOptions& options)
{
    be = std::make_unique<Backend>(device, options.n_threads);

    if (options.on_progress) {
        options.on_progress(0.0f);
    }

    mf = std::make_unique<ModelFile>(path, be->get());
    DTT_REQUIRE(Error::Cancelled, !options.should_cancel || !options.should_cancel(), "cancelled");

    transcriber();
    rep = std::make_unique<EvidenceRepairer>(*mf, *be);
    gr = std::make_unique<Grouper>(*mf, *be);

    // A ggml backend runs one graph at a time, so the drums (started in parallel on a GPU) get their own instance on
    // the same device; the weights live in device buffers both can read. On the CPU they stay in sequence: ggml's CPU
    // threads slow down sharply when two thread pools share the cores.
    if (!be->isCpu()) {
        be_drums = be->second();
    }

    dr = std::make_unique<DrumTranscriber>(*mf, be_drums ? *be_drums : *be);

    if (options.on_progress) {
        options.on_progress(1.0f);
    }
}

std::expected<Pipeline, Error> Pipeline::load(const std::filesystem::path& path, LoadOptions options)
{
    std::string reason; // why it failed, or why Auto passed over the GPU
    std::expected<Pipeline, Error> loaded = std::unexpected(Error::Internal);

    try {
        const std::u8string p8 = path.u8string(); // ggml opens files by UTF-8 name (wide on Windows)
        const std::string file(p8.begin(), p8.end());
        std::error_code ec;
        DTT_REQUIRE(Error::FileNotFound, std::filesystem::is_regular_file(path, ec), "%s", file.c_str());

        const std::vector<ggs::Device> devices = ggs::availableDevices();
        const size_t cpu = devices.size() - 1;
        const size_t device = options.device.value_or(ggs::autoDevice(devices));

        std::unique_ptr<Impl> impl;

        try {
            impl = std::make_unique<Impl>(file, device, options);
        } catch (...) {
            const CaughtError gpu = caughtError();

            if (options.device || device == cpu || !mayLoadOnCpu(gpu.error)) {
                throw;
            }

            reason = "the GPU could not be used, so the CPU runs the networks: " + gpu.reason;
            logMessage(LogLevel::Warn, reason);
        }

        if (!impl) {
            impl = std::make_unique<Impl>(file, cpu, options);
        }

        loaded = Pipeline(std::move(impl));
    } catch (...) {
        CaughtError caught = failed("load");
        reason = std::move(caught.reason);
        loaded = std::unexpected(caught.error);
    }

    if (options.error_detail != nullptr) {
        *options.error_detail = std::move(reason);
    }

    return loaded;
}

std::expected<Transcription, Error>
    Pipeline::transcribe(std::span<const float> mono, double sample_rate, const TranscribeOptions& options)
{
    const HeapTrim trim_on_return;
    mImpl->error.clear();

    try {
        return mImpl->transcribe(mono, sample_rate, options);
    } catch (...) {
        CaughtError caught = failed("transcribe");
        mImpl->error = std::move(caught.reason);
        return std::unexpected(caught.error);
    }
}

Transcription Pipeline::Impl::transcribe(std::span<const float> mono, double sample_rate, const TranscribeOptions& o)
{
    DTT_REQUIRE(Error::InvalidArgument,
                std::isfinite(sample_rate) && sample_rate >= 16000.0,
                "sample rate must be at least 16 kHz");

    // A NaN or an infinity (a damaged file) would spread through every transform and leave no notes at all: read
    // such samples as silence.
    std::vector<float> finite;

    if (std::any_of(mono.begin(), mono.end(), [](float v) { return !std::isfinite(v); })) {
        finite.assign(mono.begin(), mono.end());
        std::replace_if(finite.begin(), finite.end(), [](float v) { return !std::isfinite(v); }, 0.0f);
        mono = finite;
    }

    // should_cancel is polled between the stages, before every network call (on both backend instances: on a GPU the
    // drums run on a second thread) and, on the CPU, at every graph node. The calls are serialised and the answer
    // latches. Cleared from the backends on return, whatever it captured.
    std::mutex cancel_mutex;
    std::atomic<bool> cancelled {false};
    const std::function<bool()> poll_cancel = [&]() -> bool {
        if (!cancelled.load() && o.should_cancel) {
            const std::lock_guard<std::mutex> lock(cancel_mutex);

            if (!cancelled.load() && o.should_cancel()) {
                cancelled.store(true);
            }
        }

        return cancelled.load();
    };

    struct CancelScope {
        Impl& impl;
        ~CancelScope()
        {
            impl.be->setCancel({});

            if (impl.be_drums) {
                impl.be_drums->setCancel({});
            }
        }
    } cancel_scope {*this};
    be->setCancel(poll_cancel);

    if (be_drums) {
        be_drums->setCancel(poll_cancel);
    }

    auto report = [&](Stage s, float f) {
        float base = 0, w = 0;

        switch (s) {
            case Stage::Transcribing:
                base = 0;
                w = W_TRANSCRIBE;
                break;
            case Stage::Repairing:
                base = W_TRANSCRIBE;
                w = W_REPAIR;
                break;
            case Stage::Grouping:
                base = W_TRANSCRIBE + W_REPAIR;
                w = W_GROUP;
                break;
            case Stage::Drums:
                base = W_TRANSCRIBE + W_REPAIR + W_GROUP;
                w = W_DRUMS;
                break;
        }

        if (o.on_progress) {
            o.on_progress({s, f, o.pitched ? base + w * f : f}); // without the pitched models Drums is the one stage
        }

        return !poll_cancel();
    };

    // the wall time of every stage, as Debug log lines
    const bool timing = logEnabled(LogLevel::Debug);
    auto t_last = std::chrono::steady_clock::now();
    auto lap = [&](const char* what) {
        if (timing) {
            const auto now = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(now - t_last).count();
            logMessage(LogLevel::Debug, format("%-28s %7.2f s", what, seconds));
            t_last = now;
        }
    };

    Transcription out;
    out.seconds = mono.size() / sample_rate;

    struct DrumResult {
        std::vector<DrumHit> hits;
        DrumInfo info;
        double seconds = 0;
    };

    const bool want_drums = o.drums && sample_rate >= DRUM_MIN_RATE;
    auto run_drums = [this, mono, sample_rate] {
        const auto t0 = std::chrono::steady_clock::now();
        const Backend& backend = be_drums ? *be_drums : *be; // its cancel check: a cancel waits for this thread
        DrumResult r;
        backend.throwIfCancelled();
        std::vector<float> x44 = resample(mono.data(), mono.size(), sample_rate, 44100.0, backend.threads());
        backend.throwIfCancelled();
        r.hits = dr->transcribe(std::move(x44), &r.info);
        r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return r;
    };

    std::future<DrumResult> drums_async;

    // When this call ends early, the future waits for its thread: it then stops at its next network call.
    struct StopDrums {
        std::atomic<bool>& cancelled;
        ~StopDrums() { cancelled.store(true); }
    } stop_drums {cancelled};

    // the drums start once the transcriber pass is done (alongside the repairer and the grouper, so they do not
    // slow the transcriber down); on the CPU they run at the end
    auto start_drums = [&] {
        if (want_drums && be_drums && !drums_async.valid()) {
            drums_async = std::async(std::launch::async, run_drums);
        }
    };

    if (o.pitched) {
        const std::vector<float> x16 = resample(mono.data(), mono.size(), sample_rate, 16000.0, be->threads());
        lap("resample to 16 kHz");

        // 1. the tuning check: a recording clearly off A440 is resampled onto it (pitch and time together); every
        //    network then reads the retuned audio y, and the output times are mapped back by r
        DTT_REQUIRE(Error::Cancelled, report(Stage::Transcribing, 0.0f), "cancelled");

        const Grouper::Retune rt = gr->retune(x16.data(), x16.size());
        const std::span<const float> y = rt.shift != 0.0 ? std::span<const float>(rt.y) : std::span<const float>(x16);
        lap("tuning check (+ retune)");

        // 2. ONE transcriber pass on y, 8 s windows every 4 s. Two sinks read it as it streams: the evidence
        //    repairer's, and the grouper's store, which keeps what the grouper reads from it; maps2 is the average over
        //    the windows every 4 s, which the grouper's features read.
        auto ev_sink = rep->makeSink();
        auto gr_sink = gr->makeStoreSink();
        FanOutSink fan({ev_sink.get(), gr_sink.get()});

        Maps maps2;
        Transcriber::RunOptions ro;
        ro.hop_frac = 0.5;
        ro.sink = &fan;
        ro.tap_mask = (1u << TapSink::HIDDEN) | (1u << TapSink::STEM);
        ro.sub_maps = &maps2;
        ro.sub_step = 64000;
        ro.progress = [&](float f) { return report(Stage::Transcribing, f); };

        const Maps maps = transcriber().run(y.data(), y.size(), ro);
        lap("transcriber (one pass)");
        trimHeap(); // what the pass freed as it went: the stores' frames in flight are half a gigabyte on a long song
        start_drums();

        // 3. the evidence repairer (notes on y's time axis)
        const auto tnotes = transcriber().notes(maps);
        DTT_REQUIRE(Error::Cancelled, report(Stage::Repairing, 0.0f), "cancelled");

        RepairInfo ri;
        const auto repaired = rep->repair(maps, tnotes, *ev_sink, &ri);
        ev_sink.reset();
        lap("decode + evidence repairer");
        out.notes_transcribed = ri.transcribed;
        out.notes_dropped = ri.dropped;
        out.notes_inserted = ri.inserted;

        // 4. the grouper, from the store (it recomputes the few windows the store lacks for some note)
        DTT_REQUIRE(Error::Cancelled, report(Stage::Grouping, 0.0f), "cancelled");

        std::vector<std::array<double, 3>> notes3;
        notes3.reserve(repaired.size());

        for (const auto& r: repaired) {
            notes3.push_back({r.onset, std::max(r.offset, r.onset + MIN_END_S), static_cast<double>(r.pitch)});
        }

        std::vector<GroupTrack> tracks;

        if (!notes3.empty()) {
            // the grouper's two halves take about the same time: its features (recomputing the windows the store lacks)
            // and its network + decode
            const GroupFeatures f =
                gr->featuresFromStore(y.data(), y.size(), notes3, *gr_sink, maps2, transcriber(), [&](float g) {
                    return report(Stage::Grouping, 0.5f * g);
                });

            gr_sink.reset();
            tr.reset(); // its last use
            trimHeap(); // and the buffers of the pass
            lap("grouper features (store)");
            const GroupPredictions P =
                gr->predict(y.data(), y.size(), f, [&](float g) { return report(Stage::Grouping, 0.5f + 0.5f * g); });
            tracks = gr->tracks(f, gr->decode(f, P), rt.r);
            gr->release();
            lap("grouper network + decode");
        }

        out.tuning_cents = rt.delta;
        appendTracks(out, tracks);
    }

    tr.reset(); // also in a drums-only call: the drum model does not read it, and on the CPU its buffer is host memory

    // 5. drums (already running on a GPU, when the pitched models ran)
    if (want_drums) {
        DTT_REQUIRE(Error::Cancelled, report(Stage::Drums, 0.0f), "cancelled");

        const bool alongside = drums_async.valid(); // started after the transcriber's pass
        const DrumResult dres = alongside ? drums_async.get() : run_drums();

        if (timing && alongside) {
            logMessage(LogLevel::Debug, format("(drums ran %.2f s, in parallel)", dres.seconds));
        }

        lap(alongside ? "drums (waiting for)" : "drums");
        const auto& hits = dres.hits;
        out.drum_model = dres.info.model;

        if (!hits.empty()) {
            const int ti = static_cast<int>(out.tracks.size());
            out.tracks.push_back({"drums", 0, true});

            for (const auto& h: hits) {
                const int vel = std::clamp(static_cast<int>(std::lround(h.velocity * 127.0)), 1, 127);
                out.notes.push_back({h.onset, h.offset, h.pitch, vel, ti});
            }
        }
    }

    std::stable_sort(out.notes.begin(), out.notes.end(), [](const Note& a, const Note& b) {
        return std::tie(a.onset, a.track, a.pitch) < std::tie(b.onset, b.track, b.pitch);
    });

    report(Stage::Drums, 1.0f);
    return out;
}

} // namespace dtt
