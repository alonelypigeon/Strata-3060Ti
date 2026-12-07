// src/core/ple_vram_cache.cu - the VRAM hot cache of decoded PLE rows (see include/strata/core/ple_vram_cache.hpp).
#include "strata/core/ple_vram_cache.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <list>
#include <unordered_map>
#include <vector>

namespace strata::core {

struct PleVramCache::Impl {
    int device = 0;
    bool on = false;
    float* slab = nullptr;
    size_t cap = 0;          // slots
    int row_floats = 0;
    size_t row_bytes = 0;
    std::vector<uint32_t> slot_row;                    // slot -> row id or kEmpty
    std::unordered_map<uint32_t, std::list<uint32_t>::iterator> pos;   // row -> its LRU node
    std::list<uint32_t> lru;                           // front = MRU
    size_t hit = 0, miss = 0, used = 0;

    static constexpr uint32_t kEmpty = 0xFFFFFFFFu;

    float* slot_ptr(size_t slot) const { return slab + slot * (size_t) row_floats; }

    void touch(uint32_t id) {
        auto it = pos.find(id);
        if (it == pos.end()) return;
        lru.splice(lru.begin(), lru, it->second);
    }

    void insert(uint32_t id, const float* host_row, cudaStream_t s) {
        size_t slot;
        if (used < cap) {
            slot = used++;
            slot_row[slot] = id;
        } else {
            const uint32_t victim = lru.back();
            lru.pop_back();
            slot = slot_of_row[victim];
            pos.erase(victim);
            slot_of_row.erase(victim);
            slot_row[slot] = id;
        }
        slot_of_row[id] = slot;
        lru.push_front(id);
        pos[id] = lru.begin();
        if (cudaMemcpyAsync(slot_ptr(slot), host_row, row_bytes, cudaMemcpyHostToDevice, s) != cudaSuccess)
            std::fprintf(stderr, "ple-vram: slot upload failed: %s
", cudaGetErrorString(cudaGetLastError()));
    }

    std::unordered_map<uint32_t, size_t> slot_of_row;   // row -> slot
};

PleVramCache::PleVramCache() : impl_(new Impl()) {}
PleVramCache::~PleVramCache() { close(); delete impl_; impl_ = nullptr; }

bool PleVramCache::init(int device, size_t budget_mib, int row_floats, std::string& err) {
    close();
    Impl& I = *impl_;
    I.device = device;
    I.row_floats = row_floats > 0 ? row_floats : 0;
    I.row_bytes = (size_t) I.row_floats * sizeof(float);
    if (budget_mib == 0 || I.row_floats == 0) return true;   // off, not an error
    if (I.row_bytes == 0) { err = "ple-vram: empty row"; return false; }
    I.cap = budget_mib * 1024ull * 1024ull / I.row_bytes;
    if (I.cap < 16) { err = "ple-vram: the budget holds less than 16 rows"; return false; }
    if (cudaSetDevice(device) != cudaSuccess) { err = "ple-vram: device"; return false; }
    if (cudaMalloc((void**) &I.slab, I.cap * I.row_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "ple-vram: cudaMalloc " + std::to_string(I.cap * I.row_bytes) + " bytes failed";
        I.slab = nullptr;
        I.cap = 0;
        return false;
    }
    I.slot_row.assign(I.cap, Impl::kEmpty);
    I.on = true;
    return true;
}

bool PleVramCache::enabled() const { return impl_ != nullptr && impl_->on; }

void PleVramCache::close() {
    Impl& I = *impl_;
    if (I.slab != nullptr) {
        (void) cudaSetDevice(I.device);
        cudaFree(I.slab);
        I.slab = nullptr;
    }
    I.on = false;
    I.cap = I.used = 0;
    I.hit = I.miss = 0;
    I.lru.clear();
    I.pos.clear();
    I.slot_of_row.clear();
    I.slot_row.clear();
}

size_t PleVramCache::hits() const { return impl_->hit; }
size_t PleVramCache::misses() const { return impl_->miss; }
size_t PleVramCache::rows() const { return impl_->used; }
size_t PleVramCache::capacity() const { return impl_->cap; }

bool PleVramCache::resolve(const uint32_t* ids, size_t count, float* out_dev, cudaStream_t stream,
                           const std::function<bool(const uint32_t* miss, size_t n, float* host_out, std::string& err)>& fetch,
                           std::string& err) {
    Impl& I = *impl_;
    if (!I.on) { err = "ple-vram: resolve on a disabled cache"; return false; }
    std::vector<uint32_t> miss_ids;
    std::unordered_map<uint32_t, size_t> miss_off;   // unique row -> index in the fetched block
    for (size_t i = 0; i < count; ++i) {
        const uint32_t id = ids[i];
        if (I.pos.find(id) == I.pos.end() && miss_off.find(id) == miss_off.end()) {
            miss_off[id] = miss_ids.size();
            miss_ids.push_back(id);
        }
    }
    std::vector<float> fetched;
    if (!miss_ids.empty()) {
        fetched.resize(miss_ids.size() * (size_t) I.row_floats);
        if (!fetch(miss_ids.data(), miss_ids.size(), fetched.data(), err)) return false;
        I.miss += miss_ids.size();
    }
    for (size_t i = 0; i < count; ++i) {
        const uint32_t id = ids[i];
        auto it = I.pos.find(id);
        if (it != I.pos.end()) {
            const size_t slot = I.slot_of_row.at(id);
            if (cudaMemcpyAsync(out_dev + i * (size_t) I.row_floats, I.slot_ptr(slot), I.row_bytes,
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                err = std::string("ple-vram: hit copy: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            I.touch(id);
            ++I.hit;
        } else {
            const float* host_row = fetched.data() + miss_off.at(id) * (size_t) I.row_floats;
            if (cudaMemcpyAsync(out_dev + i * (size_t) I.row_floats, host_row, I.row_bytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = std::string("ple-vram: miss upload: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    for (size_t m = 0; m < miss_ids.size(); ++m)
        I.insert(miss_ids[m], fetched.data() + m * (size_t) I.row_floats, stream);
    return true;
}

}  // namespace strata::core
