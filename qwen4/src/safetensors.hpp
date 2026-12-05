#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

enum class DType : uint8_t {
    Unknown = 0,
    BF16,
    F16,
    F32,
    I32,
    I64,
    U8,
    I8,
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

    // Index all non-visual tensors from model_dir/model.safetensors.index.json
    bool open_model_dir(const std::string& model_dir, bool skip_visual = true);

    const TensorMeta* find(const std::string& name) const;
    const TensorMeta& require(const std::string& name) const;

    // Read raw tensor bytes into dst (thread-safe via pread)
    bool read_tensor_bytes(const TensorMeta& meta, void* dst) const;
    std::vector<uint8_t> read_tensor_vec(const std::string& name) const;

    size_t count_prefix(const std::string& prefix) const {
        size_t count = 0;
        for (const auto& entry : tensors_) count += entry.first.starts_with(prefix);
        return count;
    }
    size_t num_tensors() const { return tensors_.size(); }
    const std::string& model_dir() const { return model_dir_; }

    // Read uncompressed PyTorch zip tensor int64 vector (e.g. mtp_draft_vocab_ids.pt)
    static bool load_pt_int64_zip(const std::string& path, std::vector<int64_t>& out);

private:
    struct ShardFile {
        std::string path;
        int fd = -1;
        uint64_t file_size = 0;
    };

    std::string model_dir_;
    std::vector<ShardFile> shards_;
    std::unordered_map<std::string, TensorMeta> tensors_;
};

}  // namespace qwen4
