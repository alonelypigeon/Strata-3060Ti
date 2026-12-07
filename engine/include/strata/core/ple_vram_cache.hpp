// include/strata/core/ple_vram_cache.hpp - a VRAM hot cache of decoded PLE rows over the reader's host row cache.
//
// The PLE gather path reads rows from the SSD into a host cache, decodes them to float rows and uploads them to the
// GPU for the embedding.  In a conversation the newest tokens' rows repeat every turn, so the same rows are decoded
// and uploaded again.  This cache keeps up to `budget_mib` of decoded rows in VRAM (LRU): a hit is one device-to-device
// copy into the request's staging row; a miss goes through the caller's fetch (the reader's gather) once and lands in
// both the staging row and a cache slot.
//
// Default off: the caller enables it with a byte budget (STRATA_PLE_VRAM_MIB).  Zero size, zero code changes elsewhere.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace strata::core {

class PleVramCache {
public:
    PleVramCache();
    ~PleVramCache();
    PleVramCache(const PleVramCache&) = delete;
    PleVramCache& operator=(const PleVramCache&) = delete;

    /// budget_mib: 0 disables (init returns true and enabled() stays false).  row_floats: one decoded row's floats.
    /// The cache allocates its slab on `device` now; a failed allocation leaves it disabled with `err` set.
    bool init(int device, size_t budget_mib, int row_floats, std::string& err);
    bool enabled() const;
    void close();

    /// Fill `out_dev` (count * row_floats floats, device, contiguous) with the rows `ids[0..count)`.
    /// fetch(miss_rows, n, host_out, err) provides the missing rows' decoded floats (host, n * row_floats each,
    /// in miss order) - the caller's PleReader gather.  The copies are queued on `stream`; the caller synchronizes
    /// as it already does for the upload.
    bool resolve(const uint32_t* ids, size_t count, float* out_dev, cudaStream_t stream,
                 const std::function<bool(const uint32_t* miss, size_t n, float* host_out, std::string& err)>& fetch,
                 std::string& err);

    size_t hits() const;
    size_t misses() const;
    size_t rows() const;      ///< rows currently cached
    size_t capacity() const;  ///< rows the budget holds

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::core
