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

    /// budget_mib: 0 disables (init returns true and enabled() stays false).  A unit is one token's PLE block:
    /// `key_len` row ids and `row_floats` decoded floats.  The slab is allocated on `device` now; a failed
    /// allocation leaves the cache disabled with `err` set.
    bool init(int device, size_t budget_mib, int key_len, int row_floats, std::string& err);
    bool enabled() const;
    void close();

    /// Fill `out_dev` (units * row_floats floats, device, contiguous) with the units `keys[0..units * key_len)`.
    /// fetch(miss_keys, n, host_out, err) provides the missing units' decoded floats (host, n * row_floats each,
    /// in miss order) - the caller's PleTable gather.  The copies are queued on `stream`; the caller synchronizes
    /// as it already does for the upload.
    bool resolve(const uint32_t* keys, size_t units, float* out_dev, cudaStream_t stream,
                 const std::function<bool(const uint32_t* miss_keys, size_t n, float* host_out, std::string& err)>& fetch,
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
