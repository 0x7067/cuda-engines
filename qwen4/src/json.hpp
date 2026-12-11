#pragma once
#include "../../common/json.hpp"

namespace qwen4 {
using engines::JsonType;
using engines::JsonValue;
using engines::JsonField;
using engines::parse_json;
using engines::json_escape;
using engines::json_serialize;
namespace detail { using engines::detail::append_utf8; }
}  // namespace qwen4
