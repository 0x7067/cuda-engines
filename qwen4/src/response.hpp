#pragma once

#include "parsers.hpp"

namespace qwen4 {

// The sink sees the same reasoning, text and tool events during decoding
// and end-of-stream recovery. It chooses whether to accumulate or send them.
class ChatResponse {
public:
    ChatResponse(std::vector<std::string> stops, bool thinking, ToolSchemaMap schemas, std::string id,
                 engines::ToolMode mode = engines::ToolMode::Parallel)
        : stops_(std::move(stops)), reasoning_(thinking), tools_(std::move(schemas), std::move(id), mode) {}

    bool in_thinking() const { return reasoning_.in_thinking(); }
    const auto& calls() const { return tools_.completed_calls(); }

    template<class Sink>
    bool push(std::string_view piece, Sink&& sink) {
        std::string safe;
        bool matched = stops_.push(piece, safe);
        parse(safe, sink);
        return matched;
    }

    template<class Sink>
    void finish(Sink&& sink) {
        parse(stops_.flush(), sink);
        std::string reasoning, content;
        reasoning_.flush(reasoning, content);
        if (!reasoning.empty() || !content.empty()) sink(reasoning, tools_.push(content));
        sink({}, tools_.finish());
    }

private:
    template<class Sink>
    void parse(std::string_view safe, Sink& sink) {
        if (safe.empty()) return;
        std::string reasoning, content;
        reasoning_.push(safe, reasoning, content);
        sink(reasoning, tools_.push(content));
    }

    StopSequenceFilter stops_;
    ReasoningStreamParser reasoning_;
    QwenXmlToolParser tools_;
};

}  // namespace qwen4
