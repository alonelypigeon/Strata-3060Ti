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
    int key_len = 0;
    int row_floats = 0;
    size_t row_bytes = 0;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> pos;   // key hash -> its LRU node
    std::list<uint64_t> lru;                           // front = MRU
    std::unordered_map<uint64_t, size_t> slot_of_key;  // key hash -> slot
    size_t hit = 0, miss = 0, used = 0;

    static uint64_t hash_key(const uint32_t* k, int n) {
        uint64_t h = 1469598103934665603ull;   // FNV-1a over the key's words
        for (int i = 0; i < n; ++i) { h ^= k[i]; h *= 1099511628211ull; }
        return h;
    }

    float* slot_ptr(size_t slot) const { return slab + slot * (size_t) row_floats; }

    void touch(uint64_t key) {
        auto it = pos.find(key);
        if (it == pos.end()) return;
        lru.splice(lru.begin(), lru, it->second);
    }

    void insert(uint64_t key, const float* host_unit, cudaStream_t s) {
        size_t slot;
        if (used < cap) {
            slot = used++;
        } else {
            const uint64_t victim = lru.back();
            lru.pop_back();
            slot = slot_of_key[victim];
            pos.erase(victim);
            slot_of_key.erase(victim);
        }
        slot_of_key[key] = slot;
        lru.push_front(key);
        pos[key] = lru.begin();
        if (cudaMemcpyAsync(slot_ptr(slot), host_unit, row_bytes, cudaMemcpyHostToDevice, s) != cudaSuccess)
            std::fprintf(stderr, "ple-vram: slot upload failed: %s
", cudaGetErrorString(cudaGetLastError()));
    }
};

PleVramCache::PleVramCache() : impl_(new Impl()) {}
PleVramCache::~PleVramCache() { close(); delete impl_; impl_ = nullptr; }

bool PleVramCache::init(int device, size_t budget_mib, int key_len, int row_floats, std::string& err) {
    close();
    Impl& I = *impl_;
    I.device = device;
    I.key_len = key_len > 0 ? key_len : 0;
    I.row_floats = row_floats > 0 ? row_floats : 0;
    I.row_bytes = (size_t) I.row_floats * sizeof(float);
    if (budget_mib == 0 || I.row_floats == 0 || I.key_len == 0) return true;   // off, not an error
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
    I.slot_of_key.clear();
}

size_t PleVramCache::hits() const { return impl_->hit; }
size_t PleVramCache::misses() const { return impl_->miss; }
size_t PleVramCache::rows() const { return impl_->used; }
size_t PleVramCache::capacity() const { return impl_->cap; }

bool PleVramCache::resolve(const uint32_t* keys, size_t units, float* out_dev, cudaStream_t stream,
                           const std::function<bool(const uint32_t* miss_keys, size_t n, float* host_out, std::string& err)>& fetch,
                           std::string& err) {
    Impl& I = *impl_;
    if (!I.on) { err = "ple-vram: resolve on a disabled cache"; return false; }
    std::vector<uint64_t> hashes(units);
    std::vector<uint32_t> miss_keys;          // key words of the unique misses, in fetch order
    std::unordered_map<uint64_t, size_t> miss_at;   // hash -> unit index in the fetched block
    for (size_t u = 0; u < units; ++u) {
        const uint64_t h = Impl::hash_key(keys + u * (size_t) I.key_len, I.key_len);
        hashes[u] = h;
        if (I.pos.find(h) == I.pos.end() && miss_at.find(h) == miss_at.end()) {
            miss_at[h] = miss_at.size();
            for (int k = 0; k < I.key_len; ++k) miss_keys.push_back(keys[u * (size_t) I.key_len + (size_t) k]);
        }
    }
    std::vector<float> fetched;
    if (!miss_keys.empty()) {
        fetched.resize(miss_at.size() * (size_t) I.row_floats);
        if (!fetch(miss_keys.data(), miss_at.size(), fetched.data(), err)) return false;
        I.miss += miss_at.size();
    }
    const size_t rb = I.row_bytes;
    for (size_t u = 0; u < units; ++u) {
        float* dst = out_dev + u * (size_t) I.row_floats;
        auto it = I.pos.find(hashes[u]);
        if (it != I.pos.end()) {
            const size_t slot = I.slot_of_key.at(hashes[u]);
            if (cudaMemcpyAsync(dst, I.slot_ptr(slot), rb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                err = std::string("ple-vram: hit copy: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            I.touch(hashes[u]);
            ++I.hit;
        } else {
            const float* host_unit = fetched.data() + miss_at.at(hashes[u]) * (size_t) I.row_floats;
            if (cudaMemcpyAsync(dst, host_unit, rb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = std::string("ple-vram: miss upload: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    for (const auto& kv : miss_at) {
        const float* host_unit = fetched.data() + kv.second * (size_t) I.row_floats;
        I.insert(kv.first, host_unit, stream);
    }
    return true;
}

}  // namespace strata::core
