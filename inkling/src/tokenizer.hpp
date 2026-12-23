#pragma once

#include "json.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace inkling {

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string name;
    std::string tool_call_id;
    struct ToolCall {
        std::string id;
        std::string name;
        std::string arguments_json;
    };
    struct ContentPart {
        bool is_image = false;
        std::string text;
        int image_tokens = 0;  // rows * cols for image parts
    };
    std::vector<ToolCall> tool_calls;
    std::vector<ContentPart> parts;  // non-empty for multimodal user/tool messages
};

struct RenderOptions {
    double reasoning_effort = 0.9;   // [0.0, 0.99]
    bool parallel_tool_calls = true;
    bool continue_final_message = false;
    std::string tool_choice = "auto"; // "auto", "none", "required", or "function:<name>"
};

class Tokenizer {
public:
    bool load(const std::string& tokenizer_json_path);
    bool load_from_json_bytes(std::string_view json_bytes);

    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_piece(int32_t id) const;

    // Render OpenAI chat messages into exact Inkling-2 token IDs
    // (matches vllm/renderers/inkling_encoding.py render_inkling2_messages)
    std::vector<int32_t> render_chat_messages(
        const std::vector<ChatMessage>& messages,
        const qwen::JsonValue* tools,
        const RenderOptions& opts) const;

    // Parse reasoning_effort from JSON value (string name or float in [0.0, 0.99])
    static bool parse_reasoning_effort(const qwen::JsonValue& val, double& out);

    int32_t vocab_size() const { return static_cast<int32_t>(id_to_piece_.size()); }
    int32_t endoftext_id() const { return id_endoftext_; }
    int32_t message_user_id() const { return id_message_user_; }
    int32_t message_model_id() const { return id_message_model_; }
    int32_t message_system_id() const { return id_message_system_; }
    int32_t message_tool_id() const { return id_message_tool_; }
    int32_t content_text_id() const { return id_content_text_; }
    int32_t content_image_id() const { return id_content_image_; }
    int32_t content_model_end_sampling_id() const { return id_content_model_end_sampling_; }
    int32_t content_thinking_id() const { return id_content_thinking_; }
    int32_t end_message_id() const { return id_end_message_; }
    int32_t content_tool_error_id() const { return id_content_tool_error_; }
    int32_t content_xml_id() const { return id_content_xml_; }
    int32_t content_invoke_tool_json_id() const { return id_content_invoke_tool_json_; }
    int32_t content_invoke_tool_text_id() const { return id_content_invoke_tool_text_; }
    int32_t image_placeholder_id() const { return id_image_placeholder_; }

    bool is_special(int32_t id) const {
        return id >= 0 && static_cast<size_t>(id) < id_is_special_.size() && id_is_special_[id] != 0;
    }
    bool is_control_token(int32_t id) const {
        return id == id_endoftext_ || id == id_message_user_ || id == id_message_model_ ||
               id == id_message_system_ || id == id_message_tool_ || id == id_content_text_ ||
               id == id_content_image_ || id == id_content_model_end_sampling_ ||
               id == id_content_thinking_ || id == id_end_message_ ||
               id == id_content_tool_error_ || id == id_content_xml_ ||
               id == id_content_invoke_tool_json_ || id == id_content_invoke_tool_text_;
    }
    bool is_eos(int32_t id) const {
        return id == id_content_model_end_sampling_ || id == id_endoftext_;
    }

private:
    struct AddedToken {
        std::string content;
        int32_t id = -1;
        bool special = false;
    };

    struct MergeSlot {
        uint64_t key = 0xFFFFFFFFFFFFFFFFULL;
        uint32_t rank = 0xFFFFFFFFu;
        int32_t merged_id = -1;
    };

    void init_byte_tables();
    void insert_merge(int32_t a, int32_t b, uint32_t rank, int32_t merged_id);
    bool lookup_merge(int32_t a, int32_t b, uint32_t& rank, int32_t& merged_id) const;
    void pretokenize_and_encode(std::string_view text, std::vector<int32_t>& out) const;
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const;
    int32_t find_special(const char* name, int32_t fallback = -1) const;

    std::string byte_to_gpt2_[256];
    int32_t byte_ids_[256] = {};
    int16_t unicode_to_byte_[512];

    std::vector<std::string> id_to_piece_;
    std::vector<std::string> id_to_raw_bytes_;
    std::vector<uint8_t> id_is_special_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::vector<AddedToken> added_tokens_;

    std::vector<MergeSlot> merge_table_;
    size_t merge_mask_ = 0;

    int32_t id_endoftext_ = 199999;
    int32_t id_message_user_ = 200000;
    int32_t id_message_model_ = 200001;
    int32_t id_message_system_ = 200002;
    int32_t id_message_tool_ = 200003;
    int32_t id_content_text_ = 200004;
    int32_t id_content_image_ = 200005;
    int32_t id_content_model_end_sampling_ = 200006;
    int32_t id_content_thinking_ = 200008;
    int32_t id_end_message_ = 200010;
    int32_t id_content_tool_error_ = 200022;
    int32_t id_content_xml_ = 200024;
    int32_t id_content_invoke_tool_json_ = 200049;
    int32_t id_image_placeholder_ = 200054;
    int32_t id_content_invoke_tool_text_ = 200057;
};

}  // namespace inkling
