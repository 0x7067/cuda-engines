#include "safetensors.hpp"
#include "json.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace inkling {

namespace {

DType parse_dtype(std::string_view s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F32") return DType::F32;
    if (s == "I32") return DType::I32;
    if (s == "I64") return DType::I64;
    if (s == "U8") return DType::U8;
    if (s == "I8") return DType::I8;
    if (s == "F8_E4M3") return DType::F8_E4M3;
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

bool SafetensorsLoader::index_shard(const std::string& fpath, bool skip_visual,
                                    const std::string& name_prefix) {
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
    if (!read_exact_at(fd, &hlen, 8, 0) || hlen > static_cast<uint64_t>(st.st_size) - 8) return false;
    std::string hdr_str(hlen, '\0');
    if (!read_exact_at(fd, hdr_str.data(), hlen, 8)) return false;

    qwen::JsonValue hdr = qwen::parse_json(hdr_str);
    uint64_t data_base = 8 + hlen;
    for (const auto& kv : hdr.obj_val) {
        if (kv.first == "__metadata__") continue;
        if (skip_visual && (kv.first.rfind("model.visual.", 0) == 0 ||
                            kv.first.rfind("visual.", 0) == 0)) {
            continue;
        }

        TensorMeta tm;
        tm.name = name_prefix + kv.first;
        tm.dtype = parse_dtype(kv.second.at("dtype").as_string());
        const auto& sh = kv.second.at("shape").arr_val;
        tm.shape.reserve(sh.size());
        for (const auto& dim : sh) tm.shape.push_back(dim.as_int());
        const auto& offs = kv.second.at("data_offsets").arr_val;
        uint64_t s = static_cast<uint64_t>(offs.at(0).as_int());
        uint64_t e = static_cast<uint64_t>(offs.at(1).as_int());
        if (s > e || e > static_cast<uint64_t>(st.st_size) - data_base) return false;
        tm.shard_idx = shard_idx;
        tm.file_offset = data_base + s;
        tm.byte_size = e - s;
        tensors_.emplace(tm.name, std::move(tm));
    }
    return true;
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
    if (ifd >= 0) {
        struct stat ist {};
        if (::fstat(ifd, &ist) != 0) {
            ::close(ifd);
            return false;
        }
        std::string index_json(static_cast<size_t>(ist.st_size), '\0');
        bool ok = read_exact_at(ifd, index_json.data(), index_json.size(), 0);
        ::close(ifd);
        if (!ok) return false;

        qwen::JsonValue root = qwen::parse_json(index_json);
        const qwen::JsonValue& wmap = root.at("weight_map");

        std::unordered_set<std::string> wanted_files;
        for (const auto& kv : wmap.obj_val) {
            if (skip_visual && (kv.first.rfind("model.visual.", 0) == 0 ||
                                kv.first.rfind("visual.", 0) == 0)) {
                continue;
            }
            wanted_files.insert(kv.second.as_string());
        }

        for (const auto& fname : wanted_files) {
            if (!index_shard(model_dir + "/" + fname, skip_visual, "")) return false;
        }
        return !tensors_.empty();
    }

    // Fallback to single model.safetensors
    return index_shard(model_dir + "/model.safetensors", skip_visual, "") && !tensors_.empty();
}

bool SafetensorsLoader::open_single_file(const std::string& file_path,
                                         const std::string& name_prefix) {
    return index_shard(file_path, false, name_prefix);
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

}  // namespace inkling
