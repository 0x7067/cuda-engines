#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;

    ChatMessage() = default;
    ChatMessage(std::string r, std::string c, std::string rc = {},
                std::vector<ToolCall> tcs = {}, std::string tcid = {})
        : role(std::move(r)),
          content(std::move(c)),
          reasoning_content(std::move(rc)),
          tool_calls(std::move(tcs)),
          tool_call_id(std::move(tcid)) {}
};

struct ChatFormatOptions {
    bool has_enable_thinking = false;
    bool enable_thinking = true;
    bool add_generation_prompt = true;
    std::string reasoning_effort;   // "", "xhigh", "high", "low", "off"
    bool preserve_thinking = true;
    std::vector<std::string> tools_json;
};

// One contiguous chunk of a rendered Qwen4 conversation (from encoding_qwen4.py).
// Scaffolding uses allow_special=true; untrusted data uses allow_special=false (anti-injection).
struct EncodeSegment {
    std::string text;
    bool allow_special = false;
};

class Tokenizer {
public:
    static constexpr int32_t TOK_ENDOFTEXT       = 248044;
    static constexpr int32_t TOK_IM_START        = 248045;
    static constexpr int32_t TOK_IM_END          = 248046;
    static constexpr int32_t TOK_VISION_START    = 248053;
    static constexpr int32_t TOK_VISION_END      = 248054;
    static constexpr int32_t TOK_VISION_PAD      = 248055;
    static constexpr int32_t TOK_IMAGE_PAD       = 248056;
    static constexpr int32_t TOK_VIDEO_PAD       = 248057;
    static constexpr int32_t TOK_TOOL_CALL_OPEN  = 248058;
    static constexpr int32_t TOK_TOOL_CALL_CLOSE = 248059;
    static constexpr int32_t TOK_THINK_START     = 248068;
    static constexpr int32_t TOK_THINK_END       = 248069;

    bool load_from_json_file(const std::string& path);
    bool load_from_json_bytes(std::string_view json_bytes);

    // Encode text into token IDs. Added/special tokens are matched longest-first when parse_special=true.
    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;

    // Decode a sequence of token IDs into UTF-8 bytes.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;

    // Decode a single token ID into raw bytes (for streaming UTF-8 buffering).
    std::string decode_token_bytes(int32_t id, bool skip_special_tokens = false) const;

    bool is_eos(int32_t id) const {
        return id == TOK_IM_END || id == TOK_ENDOFTEXT;
    }

    // Qwen4 chat encoder (matches encoding_qwen4.py):
    // Produces segment IR with explicit allow_special flags for anti-injection.
    static std::string normalize_reasoning_effort(const ChatFormatOptions& opts);
    std::vector<EncodeSegment> encode_chat_segments(const std::vector<ChatMessage>& messages,
                                                    const ChatFormatOptions& opts) const;
    std::vector<int32_t> encode_chat_tokens(const std::vector<ChatMessage>& messages,
                                            const ChatFormatOptions& opts) const;

    std::string format_chat(const std::vector<ChatMessage>& messages,
                            bool enable_thinking = true,
                            bool add_generation_prompt = true) const;

    std::string format_chat_ex(const std::vector<ChatMessage>& messages,
                               const ChatFormatOptions& opts) const;

    size_t vocab_size() const { return id_to_piece_.size(); }

    // Binary serialization for .qbin embedding
    std::vector<uint8_t> serialize_binary() const;
    bool load_from_binary(const uint8_t* data, size_t size);

private:
    struct AddedToken {
        std::string content;
        int32_t id = -1;
        bool special = false;
    };

    struct MergeSlot {
        uint64_t key = 0;
        uint32_t rank = 0xFFFFFFFFu;
        int32_t merged_id = -1;
    };

    std::vector<std::string> id_to_piece_;
    std::vector<std::string> id_to_raw_bytes_;
    std::vector<uint8_t> id_is_special_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::vector<AddedToken> added_tokens_;
    std::string added_leads_;

    std::vector<MergeSlot> merge_table_;
    uint64_t merge_mask_ = 0;

    std::string byte_to_gpt2_[256];
    int32_t byte_ids_[256] = {};
    int16_t unicode_to_byte_[512];

    void init_byte_tables();
    void insert_merge(int32_t a, int32_t b, uint32_t rank, int32_t merged_id);
    bool lookup_merge(int32_t a, int32_t b, uint32_t& rank, int32_t& merged_id) const;
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const;
    void pretokenize_and_encode(std::string_view text, std::vector<int32_t>& out) const;
};

class StreamUtf8Decoder {
public:
    std::string push_token(const Tokenizer& tok, int32_t id, bool skip_special = true);
    std::string flush();

private:
    std::string pending_;
};

}  // namespace qwen4
