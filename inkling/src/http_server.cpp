#include "http_server.hpp"
#include "json.hpp"
#include "parsers.hpp"
#include "../../common/http_clients.hpp"
#include "../../common/qwen_parsers.hpp"
#include "../../common/stream_writer.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace inkling {

namespace {

static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> g_stop_server{false};
std::atomic<uint64_t> g_req_counter{0};

void sig_handler(int) {
    g_stop_server.store(true);
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_response(int fd, int status, const char* status_text,
                        const char* content_type, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n"
        << "Access-Control-Allow-Origin: *\r\n\r\n";
    std::string hdr = oss.str();
    send_str(fd, hdr);
    send_str(fd, body);
}

void send_json_error(int fd, int status, const char* status_text, const std::string& msg) {
    std::string body = "{\"error\":{\"message\":" + qwen::json_escape(msg) +
                       ",\"type\":\"invalid_request_error\"}}";
    send_http_response(fd, status, status_text, "application/json", body);
}

void send_inference_error(int fd, cuda_engines::StreamWriter* stream = nullptr) {
    const std::string body = R"({"error":{"message":"Inference failed.","type":"server_error"}})";
    if (!stream) {
        send_http_response(fd, 503, "Service Unavailable", "application/json", body);
    } else if (stream->push("data: " + body + "\n\n")) {
        stream->finish();
    }
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(int fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        if (g_stop_server.load()) return false;
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > 64 * 1024 * 1024) return false;
    }

    size_t line_end = buf.find("\r\n");
    if (line_end == std::string::npos) return false;
    std::string req_line = buf.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    if (auto q = req.path.find('?'); q != std::string::npos) req.path.resize(q);

    size_t content_len = 0;
    size_t pos = line_end + 2;
    while (pos < hdr_end) {
        size_t eol = buf.find("\r\n", pos);
        if (eol == std::string::npos || eol > hdr_end) break;
        std::string line = buf.substr(pos, eol - pos);
        pos = eol + 2;
        if (line.size() > 15 && ::strncasecmp(line.c_str(), "Content-Length:", 15) == 0) {
            content_len = static_cast<size_t>(std::strtoull(line.c_str() + 15, nullptr, 10));
        }
    }

    size_t body_start = hdr_end + 4;
    req.body = buf.substr(body_start);
    while (req.body.size() < content_len) {
        if (g_stop_server.load()) return false;
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return !g_stop_server.load();
}

std::string build_metrics_body(const InklingModel& model, const ServerConfig& cfg) {
    const auto& st = model.stats();
    uint64_t reqs = st.requests_total.load();
    uint64_t active = st.requests_active.load();
    uint64_t ptoks = st.prompt_tokens_total.load();
    uint64_t ctoks = st.cached_tokens_total.load();
    uint64_t gtoks = st.generated_tokens_total.load();
    uint64_t draft = st.dspark_draft_total.load();
    uint64_t acc = st.dspark_accepted_total.load();
    double prefill_s = st.prefill_us_total.load() / 1e6;
    double decode_s = st.decode_us_total.load() / 1e6;
    int64_t kv_tot = st.kv_pages_total.load();
    int64_t kv_used = st.kv_pages_used.load();
    double kv_perc = (kv_tot > 0) ? (static_cast<double>(kv_used) / static_cast<double>(kv_tot)) : 0.0;

    std::string lbl = "{model_name=\"" + cfg.model_name + "\"}";
    std::string vlbl = "{engine=\"0\",model_name=\"" + cfg.model_name + "\"}";
    std::ostringstream oss;
    oss << "# TYPE inkling_cuda_requests_total counter\n"
        << "inkling_cuda_requests_total" << lbl << " " << reqs << "\n"
        << "# TYPE inkling_cuda_requests_active gauge\n"
        << "inkling_cuda_requests_active" << lbl << " " << active << "\n"
        << "# TYPE inkling_cuda_prompt_tokens_total counter\n"
        << "inkling_cuda_prompt_tokens_total" << lbl << " " << ptoks << "\n"
        << "# TYPE inkling_cuda_cached_tokens_total counter\n"
        << "inkling_cuda_cached_tokens_total" << lbl << " " << ctoks << "\n"
        << "# TYPE inkling_cuda_generated_tokens_total counter\n"
        << "inkling_cuda_generated_tokens_total" << lbl << " " << gtoks << "\n"
        << "# TYPE inkling_cuda_dspark_draft_tokens_total counter\n"
        << "inkling_cuda_dspark_draft_tokens_total" << lbl << " " << draft << "\n"
        << "# TYPE inkling_cuda_dspark_accepted_tokens_total counter\n"
        << "inkling_cuda_dspark_accepted_tokens_total" << lbl << " " << acc << "\n"
        << "# TYPE inkling_cuda_prefill_seconds_total counter\n"
        << "inkling_cuda_prefill_seconds_total" << lbl << " " << prefill_s << "\n"
        << "# TYPE inkling_cuda_decode_seconds_total counter\n"
        << "inkling_cuda_decode_seconds_total" << lbl << " " << decode_s << "\n"
        // vllm:-compatible gauges/counters for existing monitoring dashboards & llm-health.yaml
        << "# TYPE vllm:num_requests_running gauge\n"
        << "vllm:num_requests_running" << vlbl << " " << active << "\n"
        << "# TYPE vllm:num_requests_waiting gauge\n"
        << "vllm:num_requests_waiting" << vlbl << " 0\n"
        << "# TYPE vllm:num_preemptions_total counter\n"
        << "vllm:num_preemptions_total" << vlbl << " 0\n"
        << "# TYPE vllm:kv_cache_usage_perc gauge\n"
        << "vllm:kv_cache_usage_perc" << vlbl << " " << kv_perc << "\n"
        << "# TYPE vllm:prompt_tokens_total counter\n"
        << "vllm:prompt_tokens_total" << vlbl << " " << ptoks << "\n"
        << "# TYPE vllm:generation_tokens_total counter\n"
        << "vllm:generation_tokens_total" << vlbl << " " << gtoks << "\n"
        << "# TYPE vllm:prefix_cache_queries_total counter\n"
        << "vllm:prefix_cache_queries_total" << vlbl << " " << ptoks << "\n"
        << "# TYPE vllm:prefix_cache_hits_total counter\n"
        << "vllm:prefix_cache_hits_total" << vlbl << " " << ctoks << "\n";
    return oss.str();
}

void parse_common_params(const qwen::JsonValue& body, GenerateParams& gp, int default_budget) {
    gp.reasoning_budget = default_budget;
    if (const auto* v = body.get("max_completion_tokens"); v && v->is_number()) {
        gp.max_tokens = std::max(1, static_cast<int>(v->as_int()));
    } else if (const auto* v2 = body.get("max_tokens"); v2 && v2->is_number()) {
        gp.max_tokens = std::max(1, static_cast<int>(v2->as_int()));
    }
    if (const auto* v = body.get("temperature"); v && v->is_number()) {
        gp.temperature = static_cast<float>(v->as_double());
    }
    if (const auto* v = body.get("top_p"); v && v->is_number()) {
        gp.top_p = static_cast<float>(v->as_double());
    }
    if (const auto* v = body.get("top_k"); v && v->is_number()) {
        gp.top_k = static_cast<int>(v->as_int());
    }
    if (const auto* v = body.get("min_p"); v && v->is_number()) {
        gp.min_p = static_cast<float>(v->as_double());
    }
    if (const auto* v = body.get("repetition_penalty"); v && v->is_number()) {
        gp.repetition_penalty = static_cast<float>(v->as_double());
    }
    if (const auto* v = body.get("seed"); v && v->is_number()) {
        gp.seed = static_cast<uint64_t>(v->as_int());
    }
    if (const auto* v = body.get("reasoning_budget"); v && v->is_number()) {
        gp.reasoning_budget = static_cast<int>(v->as_int());
    }
}

std::vector<std::string> parse_stop_sequences(const qwen::JsonValue& body) {
    std::vector<std::string> stops;
    if (const auto* sv = body.get("stop")) {
        if (sv->is_string() && !sv->str_val.empty()) {
            stops.push_back(sv->str_val);
        } else if (sv->is_array()) {
            for (const auto& s : sv->arr_val) {
                if (s.is_string() && !s.str_val.empty()) stops.push_back(s.str_val);
            }
        }
    }
    return stops;
}

bool generate_for_client(int fd, InklingModel& model, const std::vector<int32_t>& prompt,
                         const GenerateParams& params, GenerateResult& result,
                         const std::vector<PreprocessedImage>* images = nullptr,
                         const std::function<bool(int32_t)>& emit = {}) {
    // Inkling serializes generate() internally. Queue here so a cancelled
    // waiter can skip prefill before entering the model's critical section.
    static std::mutex admission;
    std::lock_guard lock(admission);
    if (g_stop_server.load() || cuda_engines::socket_client_closed(fd)) return false;
    unsigned tokens = 0;
    bool client_ok = true;
    result = model.generate(prompt, params, [&](int32_t token) {
        client_ok = !g_stop_server.load() &&
                    (emit ? emit(token) : (++tokens & 15u) != 0 || !cuda_engines::socket_client_closed(fd));
        return client_ok;
    }, images);
    return client_ok && !g_stop_server.load() && !cuda_engines::socket_client_closed(fd);
}

void handle_chat_completions(int fd, InklingModel& model, const ServerConfig& cfg,
                             const std::string& body_str) {
    qwen::JsonValue body;
    try {
        body = qwen::parse_json(body_str);
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", std::string("Invalid JSON: ") + e.what());
        return;
    }

    const qwen::JsonValue* msgs_v = body.get("messages");
    if (!msgs_v || !msgs_v->is_array()) {
        send_json_error(fd, 400, "Bad Request", "Missing 'messages' array");
        return;
    }

    std::vector<ChatMessage> msgs;
    std::vector<PreprocessedImage> images;
    msgs.reserve(msgs_v->arr_val.size());
    for (const auto& mv : msgs_v->arr_val) {
        if (!mv.is_object()) continue;
        ChatMessage cm;
        if (const auto* r = mv.get("role")) cm.role = r->as_string();
        if (const auto* n = mv.get("name"); n && n->is_string()) cm.name = n->str_val;
        if (const auto* tcid = mv.get("tool_call_id"); tcid && tcid->is_string()) cm.tool_call_id = tcid->str_val;
        if (const auto* rc = mv.get("reasoning_content"); rc && rc->is_string()) cm.reasoning_content = rc->str_val;
        else if (const auto* r2 = mv.get("reasoning"); r2 && r2->is_string()) cm.reasoning_content = r2->str_val;

        if (const auto* c = mv.get("content")) {
            if (c->is_string()) {
                cm.content = c->str_val;
            } else if (c->is_array()) {
                bool has_img_part = false;
                for (const auto& part : c->arr_val) {
                    if (part.is_object()) {
                        const auto* tv = part.get("type");
                        std::string ptype = (tv && tv->is_string()) ? tv->str_val : "";
                        if (ptype == "image_url" || ptype == "image" || ptype == "input_image") {
                            has_img_part = true;
                            break;
                        }
                    }
                }
                for (const auto& part : c->arr_val) {
                    if (part.is_string()) {
                        if (has_img_part) cm.parts.push_back({false, part.str_val, 0});
                        else cm.content += part.str_val;
                    } else if (part.is_object()) {
                        const auto* tv = part.get("type");
                        std::string ptype = (tv && tv->is_string()) ? tv->str_val : "";
                        if (ptype == "image_url" || ptype == "image" || ptype == "input_image") {
                            if (!model.has_vision()) {
                                send_json_error(fd, 400, "Bad Request", "Vision encoder (.vbin) is not loaded");
                                return;
                            }
                            std::string url;
                            if (const auto* iu = part.get("image_url")) {
                                if (iu->is_string()) url = iu->str_val;
                                else if (iu->is_object()) {
                                    if (const auto* u = iu->get("url"); u && u->is_string()) url = u->str_val;
                                }
                            } else if (const auto* im = part.get("image"); im && im->is_string()) {
                                url = im->str_val;
                            } else if (const auto* u = part.get("url"); u && u->is_string()) {
                                url = u->str_val;
                            }
                            PreprocessedImage img;
                            std::string ierr;
                            if (!decode_and_preprocess_image_url(url, img, ierr)) {
                                send_json_error(fd, 400, "Bad Request", "Image decode failed: " + ierr);
                                return;
                            }
                            int ntoks = img.num_tokens();
                            images.push_back(std::move(img));
                            cm.parts.push_back({true, "", ntoks});
                        } else if (const auto* txt = part.get("text"); txt && txt->is_string()) {
                            if (has_img_part) cm.parts.push_back({false, txt->str_val, 0});
                            else cm.content += txt->str_val;
                        }
                    }
                }
            }
        }
        if (const auto* tcs = mv.get("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tc : tcs->arr_val) {
                if (!tc.is_object()) continue;
                ChatMessage::ToolCall out_tc;
                if (const auto* idv = tc.get("id"); idv && idv->is_string()) out_tc.id = idv->str_val;
                const auto* fn = tc.get("function");
                if (fn && fn->is_object()) {
                    if (const auto* nm = fn->get("name"); nm && nm->is_string()) out_tc.name = nm->str_val;
                    if (const auto* ar = fn->get("arguments")) {
                        if (ar->is_string()) out_tc.arguments_json = ar->str_val;
                    }
                }
                cm.tool_calls.push_back(std::move(out_tc));
            }
        }
        msgs.push_back(std::move(cm));
    }

    RenderOptions ropts;
    ropts.reasoning_effort = 0.9;
    if (const auto* re = body.get("reasoning_effort")) {
        Tokenizer::parse_reasoning_effort(*re, ropts.reasoning_effort);
    }
    if (const auto* ctk = body.get("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* re = ctk->get("reasoning_effort")) {
            Tokenizer::parse_reasoning_effort(*re, ropts.reasoning_effort);
        }
        if (const auto* et = ctk->get("enable_thinking"); et && et->is_bool() && !et->bool_val) {
            ropts.reasoning_effort = 0.0;
        }
    }
    if (const auto* ptc = body.get("parallel_tool_calls"); ptc && ptc->is_bool()) {
        ropts.parallel_tool_calls = ptc->bool_val;
    }
    if (const auto* cfm = body.get("continue_final_message"); cfm && cfm->is_bool()) {
        ropts.continue_final_message = cfm->bool_val;
    }
    if (const auto* tc = body.get("tool_choice")) {
        if (tc->is_string()) ropts.tool_choice = tc->str_val;
        else if (tc->is_object()) {
            const auto* fn = tc->get("function");
            if (fn && fn->is_object()) {
                if (const auto* nm = fn->get("name"); nm && nm->is_string()) {
                    ropts.tool_choice = "function:" + nm->str_val;
                }
            }
        }
    }

    const qwen::JsonValue* tools = body.get("tools");
    std::vector<int32_t> prompt_ids = model.tokenizer().render_chat_messages(msgs, tools, ropts);

    GenerateParams gp;
    parse_common_params(body, gp, cfg.default_reasoning_budget);
    engines::StopSequenceFilter stop_filter(parse_stop_sequences(body));

    bool stream = false;
    if (const auto* sv = body.get("stream"); sv && sv->is_bool()) stream = sv->bool_val;
    bool include_usage = false;
    if (const auto* so = body.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage"); iu && iu->is_bool()) include_usage = iu->bool_val;
    }

    uint64_t req_id = g_req_counter.fetch_add(1) + 1;
    std::string chat_id = "chatcmpl-inkling-" + std::to_string(req_id);
    std::string call_prefix = "call_" + std::to_string(req_id);
    int64_t created = static_cast<int64_t>(std::time(nullptr));

    bool enable_tools = (tools && tools->is_array() && !tools->arr_val.empty());
    InklingStreamParser parser(model.tokenizer(), enable_tools, call_prefix);
    parser.seed_from_prompt(prompt_ids);

    GenerateResult res;
    const auto* image_input = images.empty() ? nullptr : &images;
    if (stream) {
        cuda_engines::StreamWriter writer(fd);
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n";
        if (!writer.push(hdr)) return;

        // Initial role chunk
        {
            std::ostringstream oss;
            oss << "data: {\"id\":" << qwen::json_escape(chat_id)
                << ",\"object\":\"chat.completion.chunk\",\"created\":" << created
                << ",\"model\":" << qwen::json_escape(cfg.model_name)
                << ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            if (!writer.push(oss.view())) return;
        }

        unsigned silent_tokens = 0;
        auto send_delta = [&](const StreamDelta& d) -> bool {
            if (d.content.empty() && d.reasoning.empty() && d.tool_calls.empty()) {
                // A tool name or argument can be buffered for many tokens.
                // Notice closed clients and retry earlier unsent bytes.
                return (++silent_tokens & 15u) != 0 || (!cuda_engines::socket_client_closed(fd) && writer.push({}));
            }
            std::ostringstream oss;
            oss << "data: {\"id\":" << qwen::json_escape(chat_id)
                << ",\"object\":\"chat.completion.chunk\",\"created\":" << created
                << ",\"model\":" << qwen::json_escape(cfg.model_name)
                << ",\"choices\":[{\"index\":0,\"delta\":{";
            bool first = true;
            if (!d.reasoning.empty()) {
                oss << "\"reasoning_content\":" << qwen::json_escape(d.reasoning);
                first = false;
            }
            if (!d.content.empty()) {
                if (!first) oss << ",";
                oss << "\"content\":" << qwen::json_escape(d.content);
                first = false;
            }
            if (!d.tool_calls.empty()) {
                if (!first) oss << ",";
                oss << "\"tool_calls\":[";
                for (size_t i = 0; i < d.tool_calls.size(); ++i) {
                    if (i) oss << ",";
                    const auto& td = d.tool_calls[i];
                    oss << "{\"index\":" << td.index;
                    if (!td.id.empty()) {
                        oss << ",\"id\":" << qwen::json_escape(td.id) << ",\"type\":\"function\"";
                    }
                    oss << ",\"function\":{";
                    bool ffirst = true;
                    if (!td.name.empty()) {
                        oss << "\"name\":" << qwen::json_escape(td.name);
                        ffirst = false;
                    }
                    if (!td.arguments.empty() || td.name.empty()) {
                        if (!ffirst) oss << ",";
                        oss << "\"arguments\":" << qwen::json_escape(td.arguments);
                    }
                    oss << "}}";
                }
                oss << "]";
            }
            oss << "},\"finish_reason\":null}]}\n\n";
            return writer.push(oss.view());
        };

        // The callback holds the model lock. Only wait for socket space after
        // generate returns, and never publish a trailer for a cancelled stream.
        bool stopped_by_seq = false;
        const bool gen_ok = generate_for_client(fd, model, prompt_ids, gp, res, image_input,
                [&](int32_t tok) {
                    StreamDelta d = parser.feed_token(tok);
                    if (stop_filter.active() && !d.content.empty()) {
                        std::string safe;
                        const bool hit = stop_filter.push(d.content, safe);
                        d.content = std::move(safe);
                        if (hit) {
                            stopped_by_seq = true;
                            if (!d.content.empty() || !d.reasoning.empty() || !d.tool_calls.empty()) {
                                if (!send_delta(d)) return false;
                            }
                            return false;
                        }
                    }
                    return send_delta(d);
                });
        if (!gen_ok && !stopped_by_seq) return;
        writer.begin_finish();
        // Finalizing the parser can publish a pending tool call. A failed
        // generation must end with an error after any already queued deltas.
        if (res.finish_reason == "error") return send_inference_error(fd, &writer);
        if (!stopped_by_seq) {
            StreamDelta tail = parser.finish();
            if (stop_filter.active()) {
                std::string safe;
                if (!tail.content.empty()) {
                    if (stop_filter.push(tail.content, safe)) stopped_by_seq = true;
                }
                if (!stopped_by_seq) safe += stop_filter.flush();
                tail.content = std::move(safe);
            }
            if (!send_delta(tail)) return;
        }

        std::string fin_reason = (!stopped_by_seq && !parser.tool_calls().empty())
            ? "tool_calls"
            : (stopped_by_seq ? "stop" : res.finish_reason);
        {
            std::ostringstream oss;
            oss << "data: {\"id\":" << qwen::json_escape(chat_id)
                << ",\"object\":\"chat.completion.chunk\",\"created\":" << created
                << ",\"model\":" << qwen::json_escape(cfg.model_name)
                << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":"
                << qwen::json_escape(fin_reason) << "}]";
            if (include_usage) {
                oss << ",\"usage\":{\"prompt_tokens\":" << res.prompt_tokens
                    << ",\"completion_tokens\":" << res.completion_tokens
                    << ",\"total_tokens\":" << (res.prompt_tokens + res.completion_tokens)
                    << ",\"prompt_tokens_details\":{\"cached_tokens\":" << res.cached_tokens << "}}";
            }
            oss << "}\n\ndata: [DONE]\n\n";
            if (!writer.push(oss.view()) || !writer.finish())
                std::fprintf(stderr, "Inkling stream delivery failed (%s)\n", chat_id.c_str());
        }
        return;
    }

    bool stopped_by_seq = false;
    std::string filtered_content;
    if (stop_filter.active()) {
        unsigned tokens = 0;
        const bool gen_ok = generate_for_client(fd, model, prompt_ids, gp, res, image_input,
                [&](int32_t tok) {
                    if ((++tokens & 15u) == 0 && cuda_engines::socket_client_closed(fd)) return false;
                    StreamDelta d = parser.feed_token(tok);
                    if (!d.content.empty()) {
                        std::string safe;
                        const bool hit = stop_filter.push(d.content, safe);
                        filtered_content += safe;
                        if (hit) {
                            stopped_by_seq = true;
                            return false;
                        }
                    }
                    return true;
                });
        if (!gen_ok && !stopped_by_seq) return;
        if (res.finish_reason == "error") return send_inference_error(fd);
        if (!stopped_by_seq) {
            StreamDelta tail = parser.finish();
            if (!tail.content.empty()) {
                std::string safe;
                if (stop_filter.push(tail.content, safe)) stopped_by_seq = true;
                filtered_content += safe;
            }
            if (!stopped_by_seq) filtered_content += stop_filter.flush();
        }
    } else {
        if (!generate_for_client(fd, model, prompt_ids, gp, res, image_input)) return;
        if (res.finish_reason == "error") return send_inference_error(fd);
        for (int32_t tok : res.token_ids) parser.feed_token(tok);
        parser.finish();
    }

    const std::string& content_out = stop_filter.active() ? filtered_content : parser.content();
    const bool has_tcs = !stopped_by_seq && !parser.tool_calls().empty();
    std::string fin_reason = has_tcs ? "tool_calls" : (stopped_by_seq ? "stop" : res.finish_reason);
    std::ostringstream oss;
    oss << "{\"id\":" << qwen::json_escape(chat_id)
        << ",\"object\":\"chat.completion\",\"created\":" << created
        << ",\"model\":" << qwen::json_escape(cfg.model_name)
        << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
    if (!content_out.empty() || !has_tcs) {
        oss << qwen::json_escape(content_out);
    } else {
        oss << "null";
    }
    if (!parser.reasoning().empty()) {
        oss << ",\"reasoning_content\":" << qwen::json_escape(parser.reasoning());
    }
    if (has_tcs) {
        oss << ",\"tool_calls\":[";
        for (size_t i = 0; i < parser.tool_calls().size(); ++i) {
            if (i) oss << ",";
            const auto& tc = parser.tool_calls()[i];
            oss << "{\"id\":" << qwen::json_escape(tc.id)
                << ",\"type\":\"function\",\"function\":{\"name\":"
                << qwen::json_escape(tc.name)
                << ",\"arguments\":" << qwen::json_escape(tc.arguments_json) << "}}";
        }
        oss << "]";
    }
    oss << "},\"finish_reason\":" << qwen::json_escape(fin_reason) << "}],"
        << "\"usage\":{\"prompt_tokens\":" << res.prompt_tokens
        << ",\"completion_tokens\":" << res.completion_tokens
        << ",\"total_tokens\":" << (res.prompt_tokens + res.completion_tokens)
        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << res.cached_tokens << "}}}";
    send_http_response(fd, 200, "OK", "application/json", oss.str());
}

void handle_completions(int fd, InklingModel& model, const ServerConfig& cfg,
                        const std::string& body_str) {
    qwen::JsonValue body;
    try {
        body = qwen::parse_json(body_str);
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", std::string("Invalid JSON: ") + e.what());
        return;
    }
    const qwen::JsonValue* pv = body.get("prompt");
    if (!pv || !pv->is_string()) {
        send_json_error(fd, 400, "Bad Request", "Missing 'prompt' string");
        return;
    }
    auto prompt_ids = model.tokenizer().encode(pv->str_val, true);
    GenerateParams gp;
    parse_common_params(body, gp, cfg.default_reasoning_budget);
    engines::StopSequenceFilter stop_filter(parse_stop_sequences(body));

    GenerateResult res;
    bool stopped_by_seq = false;
    std::string text;
    if (stop_filter.active()) {
        unsigned tokens = 0;
        const bool gen_ok = generate_for_client(fd, model, prompt_ids, gp, res, nullptr,
                [&](int32_t tok) {
                    if ((++tokens & 15u) == 0 && cuda_engines::socket_client_closed(fd)) return false;
                    std::string piece = model.tokenizer().decode_piece(tok);
                    if (!piece.empty()) {
                        std::string safe;
                        const bool hit = stop_filter.push(piece, safe);
                        text += safe;
                        if (hit) {
                            stopped_by_seq = true;
                            return false;
                        }
                    }
                    return true;
                });
        if (!gen_ok && !stopped_by_seq) return;
        if (res.finish_reason == "error") return send_inference_error(fd);
        if (!stopped_by_seq) text += stop_filter.flush();
    } else {
        if (!generate_for_client(fd, model, prompt_ids, gp, res)) return;
        if (res.finish_reason == "error") return send_inference_error(fd);
        text = model.tokenizer().decode(res.token_ids, true);
    }
    const std::string& fin_reason = stopped_by_seq ? std::string("stop") : res.finish_reason;
    uint64_t req_id = g_req_counter.fetch_add(1) + 1;
    std::ostringstream oss;
    oss << "{\"id\":\"cmpl-inkling-" << req_id << "\",\"object\":\"text_completion\",\"created\":"
        << static_cast<int64_t>(std::time(nullptr))
        << ",\"model\":" << qwen::json_escape(cfg.model_name)
        << ",\"choices\":[{\"text\":" << qwen::json_escape(text)
        << ",\"index\":0,\"finish_reason\":" << qwen::json_escape(fin_reason) << "}],"
        << "\"usage\":{\"prompt_tokens\":" << res.prompt_tokens
        << ",\"completion_tokens\":" << res.completion_tokens
        << ",\"total_tokens\":" << (res.prompt_tokens + res.completion_tokens) << "}}";
    send_http_response(fd, 200, "OK", "application/json", oss.str());
}

void handle_client(int fd, InklingModel* model, const ServerConfig* cfg) {
    struct timeval tv{300, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    HttpRequest req;
    if (read_http_request(fd, req)) {
        if (req.method == "OPTIONS") {
            send_http_response(fd, 204, "No Content", "text/plain", "");
        } else if ((req.method == "GET" && req.path == "/") || req.path == "/health" || req.path == "/healthz") {
            send_http_response(fd, 200, "OK", "application/json", "{\"status\":\"ok\"}");
        } else if (req.path == "/metrics") {
            send_http_response(fd, 200, "OK", "text/plain; version=0.0.4",
                               build_metrics_body(*model, *cfg));
        } else if (req.path == "/v1/models") {
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":" +
                               qwen::json_escape(cfg->model_name) +
                               ",\"object\":\"model\",\"owned_by\":\"inkling-cuda\",\"max_model_len\":" +
                               std::to_string(model->max_model_len()) + "}]}";
            send_http_response(fd, 200, "OK", "application/json", body);
        } else if (req.path == "/v1/chat/completions" && req.method == "POST") {
            handle_chat_completions(fd, *model, *cfg, req.body);
        } else if (req.path == "/v1/completions" && req.method == "POST") {
            handle_completions(fd, *model, *cfg, req.body);
        } else {
            send_json_error(fd, 404, "Not Found", "Unknown endpoint: " + req.path);
        }
    }
}

}  // namespace

int run_http_server(InklingModel& model, const ServerConfig& cfg) {
    std::signal(SIGINT, sig_handler);
    std::signal(SIGTERM, sig_handler);
    std::signal(SIGPIPE, SIG_IGN);

    int sfd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (sfd < 0) {
        std::perror("socket");
        return 1;
    }
    int one = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[http] Invalid bind host: %s\n", cfg.host.c_str());
        ::close(sfd);
        return 1;
    }
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(sfd);
        return 1;
    }
    if (::listen(sfd, 64) < 0) {
        std::perror("listen");
        ::close(sfd);
        return 1;
    }

    std::fprintf(stderr, "[http] Listening on http://%s:%d (model=%s, dspark=%s, max_ctx=%d)\n",
                 cfg.host.c_str(), cfg.port, cfg.model_name.c_str(),
                 model.dspark_enabled() ? "on" : "off", model.max_model_len());

    cuda_engines::HttpClients clients;
    while (!g_stop_server.load()) {
        pollfd listener{sfd, POLLIN, 0};
        if (::poll(&listener, 1, 200) <= 0 || g_stop_server.load()) continue;
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(sfd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;
        int nd = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
        clients.start(cfd, [&](int fd) { handle_client(fd, &model, &cfg); });
    }

    ::close(sfd);
    return 0;
}

}  // namespace inkling
