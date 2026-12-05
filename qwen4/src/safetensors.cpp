#include "safetensors.hpp"
#include "json.hpp"

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace qwen4 {

namespace {

DType parse_dtype(std::string_view s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F32") return DType::F32;
    if (s == "I32") return DType::I32;
    if (s == "I64") return DType::I64;
    if (s == "U8") return DType::U8;
    if (s == "I8") return DType::I8;
    return DType::Unknown;
}

bool read_exact_at(int fd, void* dst, size_t n, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, off + static_cast<off_t>(done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

}  // namespace

SafetensorsLoader::~SafetensorsLoader() {
    for (auto& s : shards_) {
        if (s.fd >= 0) ::close(s.fd);
    }
}

bool SafetensorsLoader::open_model_dir(const std::string& model_dir, bool skip_visual) {
    model_dir_ = model_dir;
    tensors_.clear();
    for (auto& s : shards_) {
        if (s.fd >= 0) ::close(s.fd);
    }
    shards_.clear();

    std::string index_path = model_dir + "/model.safetensors.index.json";
    int ifd = ::open(index_path.c_str(), O_RDONLY);
    if (ifd < 0) return false;
    struct stat ist {};
    if (::fstat(ifd, &ist) != 0) {
        ::close(ifd);
        return false;
    }
    std::string index_json(static_cast<size_t>(ist.st_size), '\0');
    bool ok = read_exact_at(ifd, index_json.data(), index_json.size(), 0);
    ::close(ifd);
    if (!ok) return false;

    JsonValue root = parse_json(index_json);
    const JsonValue& wmap = root.at("weight_map");

    std::unordered_set<std::string> wanted_files;
    for (const auto& kv : wmap.obj_val) {
        if (skip_visual && kv.first.rfind("model.visual.", 0) == 0) continue;
        if (kv.first.rfind("visual.", 0) == 0) continue;
        wanted_files.insert(kv.second.as_string());
    }

    for (const auto& fname : wanted_files) {
        std::string fpath = model_dir + "/" + fname;
        int fd = ::open(fpath.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            return false;
        }
        int shard_idx = static_cast<int>(shards_.size());
        shards_.push_back(ShardFile{fpath, fd, static_cast<uint64_t>(st.st_size)});

        uint64_t hlen = 0;
        if (!read_exact_at(fd, &hlen, 8, 0)) return false;
        std::string hdr_str(hlen, '\0');
        if (!read_exact_at(fd, hdr_str.data(), hlen, 8)) return false;

        JsonValue hdr = parse_json(hdr_str);
        uint64_t data_base = 8 + hlen;
        for (const auto& kv : hdr.obj_val) {
            if (kv.first == "__metadata__") continue;
            if (skip_visual && kv.first.rfind("model.visual.", 0) == 0) continue;
            if (kv.first.rfind("visual.", 0) == 0) continue;

            TensorMeta tm;
            tm.name = kv.first;
            tm.dtype = parse_dtype(kv.second.at("dtype").as_string());
            const auto& sh = kv.second.at("shape").arr_val;
            tm.shape.reserve(sh.size());
            for (const auto& dim : sh) tm.shape.push_back(dim.as_int());
            const auto& offs = kv.second.at("data_offsets").arr_val;
            uint64_t s = static_cast<uint64_t>(offs.at(0).as_int());
            uint64_t e = static_cast<uint64_t>(offs.at(1).as_int());
            tm.shard_idx = shard_idx;
            tm.file_offset = data_base + s;
            tm.byte_size = e - s;
            tensors_.emplace(tm.name, std::move(tm));
        }
    }
    return !tensors_.empty();
}

const TensorMeta* SafetensorsLoader::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorMeta& SafetensorsLoader::require(const std::string& name) const {
    const TensorMeta* p = find(name);
    if (!p) throw std::runtime_error("Missing tensor in safetensors: " + name);
    return *p;
}

bool SafetensorsLoader::read_tensor_bytes(const TensorMeta& meta, void* dst) const {
    if (meta.shard_idx < 0 || static_cast<size_t>(meta.shard_idx) >= shards_.size()) {
        return false;
    }
    return read_exact_at(shards_[meta.shard_idx].fd, dst, meta.byte_size,
                         static_cast<off_t>(meta.file_offset));
}

std::vector<uint8_t> SafetensorsLoader::read_tensor_vec(const std::string& name) const {
    const TensorMeta& m = require(name);
    std::vector<uint8_t> buf(m.byte_size);
    if (!read_tensor_bytes(m, buf.data())) {
        throw std::runtime_error("Failed reading tensor: " + name);
    }
    return buf;
}

bool SafetensorsLoader::load_pt_int64_zip(const std::string& path, std::vector<int64_t>& out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(st.st_size));
    bool ok = read_exact_at(fd, buf.data(), buf.size(), 0);
    ::close(fd);
    if (!ok) return false;

    // Walk uncompressed ZIP local file headers (magic 0x04034b50) to find "*/data/0"
    size_t pos = 0;
    while (pos + 30 <= buf.size()) {
        uint32_t sig = 0;
        std::memcpy(&sig, buf.data() + pos, 4);
        if (sig != 0x04034B50u) break;
        uint16_t flags = 0, method = 0, name_len = 0, extra_len = 0;
        uint32_t comp_size = 0, uncomp_size = 0;
        std::memcpy(&flags, buf.data() + pos + 6, 2);
        std::memcpy(&method, buf.data() + pos + 8, 2);
        std::memcpy(&comp_size, buf.data() + pos + 18, 4);
        std::memcpy(&uncomp_size, buf.data() + pos + 22, 4);
        std::memcpy(&name_len, buf.data() + pos + 26, 2);
        std::memcpy(&extra_len, buf.data() + pos + 28, 2);
        size_t name_off = pos + 30;
        size_t data_off = name_off + name_len + extra_len;
        if (data_off > buf.size()) break;

        std::string_view fname(reinterpret_cast<const char*>(buf.data() + name_off), name_len);
        // Handle data descriptor bit (bit 3) if sizes are 0 in local header: scan central dir instead if needed
        uint32_t actual_size = comp_size;
        if ((flags & 0x8u) != 0 && comp_size == 0) {
            // Find central directory (End of central directory 0x06054b50)
            for (size_t eocd = buf.size() - 22; eocd > 0; --eocd) {
                uint32_t esig = 0;
                std::memcpy(&esig, buf.data() + eocd, 4);
                if (esig == 0x06054B50u) {
                    uint32_t cd_off = 0, cd_sz = 0;
                    std::memcpy(&cd_sz, buf.data() + eocd + 12, 4);
                    std::memcpy(&cd_off, buf.data() + eocd + 16, 4);
                    size_t cp = cd_off;
                    while (cp + 46 <= buf.size() && cp < cd_off + cd_sz) {
                        uint32_t csig = 0;
                        std::memcpy(&csig, buf.data() + cp, 4);
                        if (csig != 0x02014B50u) break;
                        uint16_t cm = 0, cnl = 0, cel = 0, ccl = 0;
                        uint32_t ccs = 0, clh_off = 0;
                        std::memcpy(&cm, buf.data() + cp + 10, 2);
                        std::memcpy(&ccs, buf.data() + cp + 20, 4);
                        std::memcpy(&cnl, buf.data() + cp + 28, 2);
                        std::memcpy(&cel, buf.data() + cp + 30, 2);
                        std::memcpy(&ccl, buf.data() + cp + 32, 2);
                        std::memcpy(&clh_off, buf.data() + cp + 42, 4);
                        std::string_view cname(reinterpret_cast<const char*>(buf.data() + cp + 46), cnl);
                        if (cname.size() >= 7 && cname.substr(cname.size() - 7) == "/data/0" && cm == 0) {
                            uint16_t lnl = 0, lel = 0;
                            std::memcpy(&lnl, buf.data() + clh_off + 26, 2);
                            std::memcpy(&lel, buf.data() + clh_off + 28, 2);
                            size_t ld_off = clh_off + 30 + lnl + lel;
                            if (ld_off + ccs <= buf.size() && (ccs % 8) == 0) {
                                out.resize(ccs / 8);
                                std::memcpy(out.data(), buf.data() + ld_off, ccs);
                                return true;
                            }
                        }
                        cp += 46 + cnl + cel + ccl;
                    }
                    break;
                }
            }
            return false;
        }

        if (fname.size() >= 7 && fname.substr(fname.size() - 7) == "/data/0" &&
            method == 0 && (actual_size % 8) == 0 && data_off + actual_size <= buf.size()) {
            out.resize(actual_size / 8);
            std::memcpy(out.data(), buf.data() + data_off, actual_size);
            return true;
        }
        pos = data_off + actual_size;
    }
    return false;
}

}  // namespace qwen4
