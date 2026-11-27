#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling {

enum class DType : uint8_t {
    Unknown = 0,
    BF16,
    F16,
    F32,
    I32,
    I64,
    U8,
    I8,
    F8_E4M3,
};

struct TensorMeta {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    int shard_idx = -1;
    uint64_t file_offset = 0;  // Absolute byte offset in shard file
    uint64_t byte_size = 0;
};

class SafetensorsLoader {
public:
    ~SafetensorsLoader();

    // Open all tensors from model_dir/model.safetensors.index.json (or single file)
    bool open_model_dir(const std::string& model_dir, bool skip_visual = false);

    // Open a single safetensors file (e.g., mtp.safetensors), optionally adding a prefix
    bool open_single_file(const std::string& file_path, const std::string& name_prefix = "");

    const TensorMeta* find(const std::string& name) const;
    const TensorMeta& require(const std::string& name) const;

    // Read raw tensor bytes into dst (thread-safe via pread)
    bool read_tensor_bytes(const TensorMeta& meta, void* dst) const;
    std::vector<uint8_t> read_tensor_vec(const std::string& name) const;

    size_t num_tensors() const { return tensors_.size(); }
    const std::string& model_dir() const { return model_dir_; }

private:
    bool index_shard(const std::string& fpath, bool skip_visual, const std::string& name_prefix);

    struct ShardFile {
        std::string path;
        int fd = -1;
        uint64_t file_size = 0;
    };

    std::string model_dir_;
    std::vector<ShardFile> shards_;
    std::unordered_map<std::string, TensorMeta> tensors_;
};

}  // namespace inkling
