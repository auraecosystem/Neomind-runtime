// SPDX-License-Identifier: Apache-2.0
#include "http_server.h"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <nlohmann/json.hpp>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

#include "chat_prompt.h"

namespace neomind_rkllm {

namespace {

bool write_all(int fd, const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    ssize_t n = send(fd, p + off, len - off, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

bool send_chunk(int fd, const std::string& payload) {
  char hdr[32];
  int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
  if (!write_all(fd, hdr, static_cast<size_t>(hlen))) return false;
  if (!payload.empty() && !write_all(fd, payload.data(), payload.size())) return false;
  return write_all(fd, "\r\n", 2);
}

void send_json_response(int fd, int status, const std::string& status_text, const nlohmann::json& body) {
  std::string s = body.dump();
  char hdr[512];
  int hlen = std::snprintf(
      hdr, sizeof(hdr),
      "HTTP/1.1 %d %s\r\nContent-Type: application/json; charset=utf-8\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Headers: *\r\n"
      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
      status, status_text.c_str(), s.size());
  write_all(fd, hdr, static_cast<size_t>(hlen));
  write_all(fd, s.data(), s.size());
}

void send_no_content_response(int fd) {
  const char* hdr =
      "HTTP/1.1 204 No Content\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Headers: *\r\n"
      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      "Content-Length: 0\r\nConnection: close\r\n\r\n";
  write_all(fd, hdr, std::strlen(hdr));
}

void send_error_response(
    int fd,
    int status,
    const std::string& status_text,
    const std::string& type,
    const std::string& message) {
  send_json_response(
      fd, status, status_text,
      {{"error", {{"message", message}, {"type", type}, {"code", status}}}});
}

bool read_http_request(
    int fd,
    std::string& method,
    std::string& path,
    std::string& auth_header,
    std::string& body,
    int timeout_sec) {
  struct timeval tv {};
  tv.tv_sec = timeout_sec > 0 ? timeout_sec : 600;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  std::string raw;
  raw.reserve(4096);
  size_t hdr_end = std::string::npos;
  char buf[4096];

  while (true) {
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    raw.append(buf, static_cast<size_t>(n));
    hdr_end = raw.find("\r\n\r\n");
    if (hdr_end != std::string::npos) break;
    if (raw.size() > 64 * 1024) return false;
  }

  std::string header_block = raw.substr(0, hdr_end);
  size_t line_end = header_block.find("\r\n");
  std::string req_line = (line_end == std::string::npos) ? header_block : header_block.substr(0, line_end);
  size_t sp1 = req_line.find(' ');
  size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) {
    return false;
  }
  method = req_line.substr(0, sp1);
  path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  size_t q = path.find('?');
  if (q != std::string::npos) {
    path.resize(q);
  }

  auth_header.clear();
  size_t content_len = 0;
  size_t pos = (line_end == std::string::npos) ? header_block.size() : line_end + 2;
  while (pos < header_block.size()) {
    size_t next = header_block.find("\r\n", pos);
    std::string line = (next == std::string::npos)
                           ? header_block.substr(pos)
                           : header_block.substr(pos, next - pos);
    size_t colon = line.find(':');
    if (colon != std::string::npos) {
      std::string key = line.substr(0, colon);
      for (char& ch : key) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
      }
      std::string val = line.substr(colon + 1);
      size_t first_non_ws = val.find_first_not_of(" \t");
      if (first_non_ws != std::string::npos) {
        val.erase(0, first_non_ws);
      } else {
        val.clear();
      }
      if (key == "content-length") {
        content_len = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
      } else if (key == "authorization") {
        auth_header = std::move(val);
      }
    }
    if (next == std::string::npos) break;
    pos = next + 2;
  }

  if (content_len > 32 * 1024 * 1024) {
    return false;
  }

  size_t body_start = hdr_end + 4;
  body = raw.substr(body_start);
  while (body.size() < content_len) {
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    body.append(buf, static_cast<size_t>(n));
  }
  if (body.size() > content_len) {
    body.resize(content_len);
  }
  return true;
}

bool truthy(const nlohmann::json& v, bool fallback) {
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_number_integer()) return v.get<int64_t>() != 0;
  if (v.is_string()) {
    std::string s = v.get<std::string>();
    return s == "true" || s == "1" || s == "yes";
  }
  return fallback;
}

std::string gen_chat_id() {
  static std::atomic<uint64_t> seq{1};
  return "chatcmpl-rk-" + std::to_string(seq.fetch_add(1));
}

bool is_socket_disconnected(int fd) {
  struct pollfd pfd {};
  pfd.fd = fd;
  pfd.events = POLLHUP | POLLERR | POLLRDHUP;
  int r = poll(&pfd, 1, 0);
  if (r > 0 && (pfd.revents & (POLLHUP | POLLERR | POLLRDHUP))) {
    return true;
  }
  return false;
}

nlohmann::json build_usage_json(const GenerateStats& st) {
  nlohmann::json u;
  u["prompt_tokens"] = st.prompt_tokens;
  u["completion_tokens"] = st.completion_tokens;
  u["total_tokens"] = st.prompt_tokens + st.completion_tokens;
  u["prompt_tokens_details"] = {{"cached_tokens", st.reused_tokens}};
  u["thinking_tokens"] = st.thinking_tokens;
  if (st.forced_answer_close) {
    u["forced_answer_close"] = 1;
  }
  u["prefill_ms"] = static_cast<int64_t>(st.prefill_ms + 0.5);
  u["decode_ms"] = static_cast<int64_t>(st.decode_ms + 0.5);
  return u;
}

nlohmann::json build_timings_json(const GenerateStats& st) {
  double pps = (st.prefill_ms > 0.0 && st.prefill_tokens > 0)
                   ? static_cast<double>(st.prefill_tokens) / (st.prefill_ms / 1000.0)
                   : 0.0;
  double tps = (st.decode_ms > 0.0 && st.completion_tokens > 0)
                   ? static_cast<double>(st.completion_tokens) / (st.decode_ms / 1000.0)
                   : 0.0;
  return {
      {"cache_n", st.reused_tokens},
      {"prompt_n", st.prefill_tokens},
      {"tokenize_ms", st.tokenize_ms},
      {"clear_kv_ms", st.clear_kv_ms},
      {"prompt_ms", st.prefill_ms},
      {"prompt_per_second", pps},
      {"predicted_n", st.completion_tokens},
      {"predicted_ms", st.decode_ms},
      {"predicted_per_second", tps},
  };
}

}  // namespace

HttpServer::HttpServer(const ServerConfig& cfg, RknnEngine& engine)
    : cfg_(cfg), engine_(engine) {}

HttpServer::~HttpServer() {
  stop();
}

int HttpServer::start() {
  listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    std::perror("[http] socket");
    return -1;
  }
  int yes = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

  struct sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
  if (cfg_.host.empty() || cfg_.host == "0.0.0.0") {
    addr.sin_addr.s_addr = INADDR_ANY;
  } else if (inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
    std::fprintf(stderr, "[http] invalid host IP: %s\n", cfg_.host.c_str());
    close(listen_fd_);
    listen_fd_ = -1;
    return -1;
  }

  if (bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("[http] bind");
    close(listen_fd_);
    listen_fd_ = -1;
    return -1;
  }
  if (listen(listen_fd_, 32) < 0) {
    std::perror("[http] listen");
    close(listen_fd_);
    listen_fd_ = -1;
    return -1;
  }
  running_ = true;
  std::fprintf(stderr, "[http] listening on http://%s:%d alias=%s\n",
               cfg_.host.c_str(), cfg_.port, cfg_.model_alias.c_str());
  return 0;
}

void HttpServer::stop() {
  bool expected = true;
  if (running_.compare_exchange_strong(expected, false) && listen_fd_ >= 0) {
    shutdown(listen_fd_, SHUT_RDWR);
    close(listen_fd_);
    listen_fd_ = -1;
  }
}

void HttpServer::wait_forever() {
  while (running_) {
    struct sockaddr_in cli {};
    socklen_t clen = sizeof(cli);
    int cfd = accept(listen_fd_, reinterpret_cast<struct sockaddr*>(&cli), &clen);
    if (cfd < 0) {
      if (errno == EINTR && running_) continue;
      break;
    }
    int nodelay = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    std::thread(&HttpServer::handle_client, this, cfd).detach();
  }
}

void HttpServer::handle_client(int client_fd) {
  std::string method, path, auth_header, body;
  if (!read_http_request(client_fd, method, path, auth_header, body, cfg_.request_timeout_sec)) {
    close(client_fd);
    return;
  }

  if (method == "OPTIONS") {
    send_no_content_response(client_fd);
    close(client_fd);
    return;
  }

  if (method == "GET" && (path == "/health" || path == "/healthz")) {
    send_json_response(client_fd, 200, "OK", {{"status", "ok"}});
    close(client_fd);
    return;
  }

  if (!cfg_.api_key.empty() && auth_header != ("Bearer " + cfg_.api_key)) {
    send_error_response(client_fd, 401, "Unauthorized", "authentication_error", "Invalid or missing API key");
    close(client_fd);
    return;
  }

  if (method == "GET" && (path == "/v1/models" || path == "/models")) {
    const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();
    nlohmann::json model_meta = {
        {"vocab_type", 2},
        {"n_vocab", engine_.vocab_size()},
        {"n_ctx_train", engine_.model_max_context_len()},
        {"n_embd", engine_.embed_dim()},
        {"modalities", {{"vision", engine_.has_vision()}, {"audio", engine_.has_audio()}}},
    };
    nlohmann::json resp = {
        {"object", "list"},
        {"models", {{{"name", cfg_.model_alias}, {"model", cfg_.model_alias}}}},
        {"data",
         {{
             {"id", cfg_.model_alias},
             {"object", "model"},
             {"created", created},
             {"owned_by", "llamacpp"},
             {"meta", model_meta},
         }}},
    };
    send_json_response(client_fd, 200, "OK", resp);
    close(client_fd);
    return;
  }

  if (method == "GET" && path == "/props") {
    const bool supports_thinking = engine_.has_think_tags() || !engine_.uses_chatml();
    nlohmann::json props = {
        {"version", kServerVersion},
        {"build_info", std::string("neomind-rkllm-server ") + kServerVersion + " (rknn3)"},
        {"default_generation_settings",
         {
             {"model", cfg_.model_path},
             {"n_ctx", engine_.max_context_len()},
             {"params",
              {
                  {"n_ctx", engine_.max_context_len()},
                  {"n_predict", cfg_.default_max_new_tokens},
                  {"temperature", cfg_.default_temp},
                  {"top_p", cfg_.default_top_p},
                  {"top_k", cfg_.default_top_k},
              }},
         }},
        {"total_slots", 1},
        {"model_path", cfg_.model_path},
        {"model_alias", cfg_.model_alias},
        {"modalities", {{"vision", engine_.has_vision()}, {"audio", engine_.has_audio()}}},
        {"chat_template_caps",
         {
             {"supports_tools", true},
             {"supports_tool_calls", true},
             {"supports_parallel_tool_calls", true},
             {"supports_system_role", true},
             {"supports_thinking", supports_thinking},
         }},
    };
    send_json_response(client_fd, 200, "OK", props);
    close(client_fd);
    return;
  }

  if (method == "GET" && path == "/slots") {
    nlohmann::json slots = nlohmann::json::array({
        {
            {"id", 0},
            {"n_ctx", engine_.max_context_len()},
            {"is_processing", engine_.is_busy()},
            {"model", cfg_.model_alias},
        },
    });
    send_json_response(client_fd, 200, "OK", slots);
    close(client_fd);
    return;
  }

  if (method == "POST" && path == "/tokenize") {
    nlohmann::json tj;
    try {
      tj = nlohmann::json::parse(body);
    } catch (const std::exception& e) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          std::string("invalid JSON: ") + e.what());
      close(client_fd);
      return;
    }
    if (!tj.is_object() || !tj.contains("content") || !tj["content"].is_string()) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          "'content' string is required");
      close(client_fd);
      return;
    }
    bool add_special = tj.contains("add_special") && truthy(tj["add_special"], false);
    std::vector<int32_t> toks = engine_.tokenize_for_api(tj["content"].get<std::string>(), add_special);
    send_json_response(client_fd, 200, "OK", {{"tokens", toks}});
    close(client_fd);
    return;
  }

  if (method == "POST" && path == "/detokenize") {
    nlohmann::json dj;
    try {
      dj = nlohmann::json::parse(body);
    } catch (const std::exception& e) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          std::string("invalid JSON: ") + e.what());
      close(client_fd);
      return;
    }
    if (!dj.is_object() || !dj.contains("tokens") || !dj["tokens"].is_array()) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          "'tokens' integer array is required");
      close(client_fd);
      return;
    }
    std::vector<int32_t> toks;
    toks.reserve(dj["tokens"].size());
    for (const auto& t : dj["tokens"]) {
      if (!t.is_number_integer()) {
        send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                            "'tokens' must contain integers");
        close(client_fd);
        return;
      }
      toks.push_back(t.get<int32_t>());
    }
    std::string text = engine_.detokenize_for_api(std::move(toks));
    send_json_response(client_fd, 200, "OK", {{"content", text}});
    close(client_fd);
    return;
  }

  if (method != "POST" || (path != "/v1/chat/completions" && path != "/chat/completions")) {
    send_error_response(client_fd, 404, "Not Found", "not_found_error", "not found");
    close(client_fd);
    return;
  }

  nlohmann::json j;
  try {
    j = nlohmann::json::parse(body);
  } catch (const std::exception& e) {
    send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                        std::string("invalid JSON: ") + e.what());
    close(client_fd);
    return;
  }

  if (!j.is_object() || !j.contains("messages")) {
    send_error_response(client_fd, 400, "Bad Request", "invalid_request_error", "'messages' is required");
    close(client_fd);
    return;
  }

  SparkPromptOptions popts;
  popts.enable_thinking = cfg_.default_thinking;
  popts.reasoning_effort = cfg_.default_effort;

  if (j.contains("enable_thinking")) {
    popts.enable_thinking = truthy(j["enable_thinking"], popts.enable_thinking);
  }
  if (j.contains("reasoning_effort") && j["reasoning_effort"].is_string()) {
    std::string e = j["reasoning_effort"].get<std::string>();
    if (e == "none" || e == "minimal") popts.enable_thinking = false;
    else if (e == "low" || e == "high") popts.reasoning_effort = e;
  }
  nlohmann::json extra = (j.contains("extra_body") && j["extra_body"].is_object())
                             ? j["extra_body"]
                             : nlohmann::json::object();
  if (j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object()) {
    const auto& k = j["chat_template_kwargs"];
    if (k.contains("enable_thinking")) popts.enable_thinking = truthy(k["enable_thinking"], popts.enable_thinking);
    if (k.contains("thinking")) popts.enable_thinking = truthy(k["thinking"], popts.enable_thinking);
  }
  if (extra.contains("enable_thinking")) {
    popts.enable_thinking = truthy(extra["enable_thinking"], popts.enable_thinking);
  }

  if (j.contains("response_format") && j["response_format"].is_object()) {
    const auto& rf = j["response_format"];
    if (rf.contains("type") && rf["type"].is_string()) {
      const std::string rtype = rf["type"].get<std::string>();
      if (rtype == "json_object") {
        popts.json_mode = true;
      } else if (rtype == "json_schema") {
        popts.json_mode = true;
        if (rf.contains("json_schema") && rf["json_schema"].is_object() &&
            rf["json_schema"].contains("schema")) {
          popts.json_schema_hint = rf["json_schema"]["schema"].dump();
        }
      }
    }
  }

  if (j.contains("tool_choice")) {
    const auto& tc = j["tool_choice"];
    if (tc.is_string()) {
      popts.tool_choice = tc.get<std::string>();
      if (popts.tool_choice == "required") popts.require_tool = true;
    } else if (tc.is_object() && tc.contains("function") && tc["function"].is_object() &&
               tc["function"].contains("name") && tc["function"]["name"].is_string()) {
      popts.tool_choice = "required";
      popts.require_tool = true;
      popts.forced_tool_name = tc["function"]["name"].get<std::string>();
    }
  }

  popts.image_placeholder = cfg_.vision_start;
  nlohmann::json tools = j.contains("tools") ? j["tools"] : nlohmann::json::array();
  SparkPromptResult formatted = engine_.uses_chatml()
                                    ? format_chatml_prompt(j["messages"], tools, popts)
                                    : format_spark_prompt(j["messages"], tools, popts);
  if (!formatted.ok) {
    send_error_response(client_fd, 400, "Bad Request", "invalid_request_error", formatted.error);
    close(client_fd);
    return;
  }
  if (j.contains("image_data") &&
      !apply_llama_image_data(j["image_data"], formatted, cfg_.vision_start)) {
    send_error_response(client_fd, 400, "Bad Request", "invalid_request_error", formatted.error);
    close(client_fd);
    return;
  }
  if (!formatted.audios.empty() && !engine_.has_audio()) {
    send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                        "audio input is not supported by this model");
    close(client_fd);
    return;
  }
  if (!formatted.images.empty() && !engine_.has_vision()) {
    send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                        "image input is not supported by this model");
    close(client_fd);
    return;
  }

  GenerateRequest greq;
  greq.prompt_text = std::move(formatted.text);
  greq.images = std::move(formatted.images);
  greq.enable_thinking = popts.enable_thinking;
  greq.parse_tools = formatted.parse_tools;
  greq.start_in_thinking = formatted.start_in_thinking;
  greq.reasoning_format = cfg_.default_reasoning_format;
  if (j.contains("reasoning_format") && j["reasoning_format"].is_string()) {
    greq.reasoning_format = j["reasoning_format"].get<std::string>();
  } else if (extra.contains("reasoning_format") && extra["reasoning_format"].is_string()) {
    greq.reasoning_format = extra["reasoning_format"].get<std::string>();
  }
  auto add_stops = [&](const nlohmann::json& obj) {
    if (!obj.contains("stop")) return;
    const auto& st = obj["stop"];
    if (st.is_string()) {
      std::string s = st.get<std::string>();
      if (!s.empty()) greq.stops.push_back(std::move(s));
    } else if (st.is_array()) {
      for (const auto& item : st) {
        if (item.is_string()) {
          std::string s = item.get<std::string>();
          if (!s.empty()) greq.stops.push_back(std::move(s));
        }
      }
    }
  };
  add_stops(j);
  add_stops(extra);

  greq.cache_prompt = true;
  if (j.contains("cache_prompt") && j["cache_prompt"].is_boolean()) {
    greq.cache_prompt = j["cache_prompt"].get<bool>();
  } else if (extra.contains("cache_prompt") && extra["cache_prompt"].is_boolean()) {
    greq.cache_prompt = extra["cache_prompt"].get<bool>();
  }

  greq.temperature = cfg_.default_temp;
  greq.top_p = cfg_.default_top_p;
  greq.top_k = cfg_.default_top_k;
  greq.repeat_penalty = cfg_.default_repeat_penalty;
  greq.freq_penalty = cfg_.default_freq_penalty;
  greq.pres_penalty = cfg_.default_pres_penalty;
  greq.thinking_budget = cfg_.default_thinking_budget;

  auto get_float = [&](const nlohmann::json& obj, const char* k, float& dst) {
    if (obj.contains(k) && obj[k].is_number()) dst = obj[k].get<float>();
  };
  get_float(j, "temperature", greq.temperature);
  get_float(j, "top_p", greq.top_p);
  get_float(j, "repeat_penalty", greq.repeat_penalty);
  get_float(j, "repetition_penalty", greq.repeat_penalty);
  get_float(j, "frequency_penalty", greq.freq_penalty);
  get_float(j, "presence_penalty", greq.pres_penalty);
  if (j.contains("top_k") && j["top_k"].is_number_integer()) greq.top_k = j["top_k"].get<int>();
  get_float(extra, "temperature", greq.temperature);
  get_float(extra, "top_p", greq.top_p);
  get_float(extra, "repeat_penalty", greq.repeat_penalty);
  if (extra.contains("top_k") && extra["top_k"].is_number_integer()) greq.top_k = extra["top_k"].get<int>();

  for (const char* k : {"max_tokens", "max_completion_tokens", "n_predict", "max_new_tokens"}) {
    if (j.contains(k) && j[k].is_number_integer() && greq.max_new_tokens == 0) {
      int v = j[k].get<int>();
      if (v > 0) greq.max_new_tokens = v;
    }
  }
  if (extra.contains("n_predict") && extra["n_predict"].is_number_integer() && greq.max_new_tokens == 0) {
    int v = extra["n_predict"].get<int>();
    if (v > 0) greq.max_new_tokens = v;
  }

  if (j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object()) {
    const auto& k = j["chat_template_kwargs"];
    if (k.contains("thinking_budget") && k["thinking_budget"].is_number_integer()) {
      greq.thinking_budget = std::max(0, k["thinking_budget"].get<int>());
    }
    if (k.contains("reasoning_budget") && k["reasoning_budget"].is_number_integer()) {
      greq.thinking_budget = std::max(0, k["reasoning_budget"].get<int>());
    }
  }
  if (j.contains("thinking_budget") && j["thinking_budget"].is_number_integer()) {
    greq.thinking_budget = std::max(0, j["thinking_budget"].get<int>());
  }
  if (j.contains("reasoning_budget") && j["reasoning_budget"].is_number_integer()) {
    greq.thinking_budget = std::max(0, j["reasoning_budget"].get<int>());
  }
  if (extra.contains("thinking_budget") && extra["thinking_budget"].is_number_integer()) {
    greq.thinking_budget = std::max(0, extra["thinking_budget"].get<int>());
  }
  if (extra.contains("reasoning_budget") && extra["reasoning_budget"].is_number_integer()) {
    greq.thinking_budget = std::max(0, extra["reasoning_budget"].get<int>());
  }
  if (j.contains("seed") && j["seed"].is_number_integer()) {
    int64_t s = j["seed"].get<int64_t>();
    if (s > 0) greq.seed = static_cast<uint64_t>(s);
  }

  const bool stream = j.contains("stream") && truthy(j["stream"], false);
  const std::string cid = gen_chat_id();
  const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                              std::chrono::system_clock::now().time_since_epoch())
                              .count();

  if (!stream) {
    std::string reasoning_acc;
    std::string content_acc;
    std::vector<nlohmann::json> tool_calls_acc;

    EngineCallbacks cb;
    cb.stream.on_reasoning = [&](const std::string& s) { reasoning_acc += s; };
    cb.stream.on_content = [&](const std::string& s) { content_acc += s; };
    cb.stream.on_tool_call = [&](const ParsedToolCall& tc) {
      tool_calls_acc.push_back({
          {"id", tc.id},
          {"type", "function"},
          {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}},
      });
    };
    cb.is_aborted = [&]() { return is_socket_disconnected(client_fd); };

    GenerateStats st = engine_.generate(greq, cb);
    if (st.ret != 0) {
      send_error_response(client_fd, 500, "Internal Server Error", "server_error", st.error);
      close(client_fd);
      return;
    }

    nlohmann::json msg = {{"role", "assistant"}};
    if (!tool_calls_acc.empty()) {
      msg["content"] = content_acc.empty() ? nlohmann::json(nullptr) : nlohmann::json(content_acc);
      msg["tool_calls"] = tool_calls_acc;
    } else {
      msg["content"] = content_acc;
    }
    if (!reasoning_acc.empty()) {
      msg["reasoning_content"] = reasoning_acc;
    }

    nlohmann::json resp = {
        {"id", cid},
        {"object", "chat.completion"},
        {"created", created},
        {"model", cfg_.model_alias},
        {"choices", {{{"index", 0}, {"message", msg}, {"finish_reason", st.finish_reason}}}},
        {"usage", build_usage_json(st)},
        {"timings", build_timings_json(st)},
    };
    send_json_response(client_fd, 200, "OK", resp);
    close(client_fd);
    return;
  }

  // Streaming SSE response
  const char* sse_hdr =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/event-stream; charset=utf-8\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Headers: *\r\n"
      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      "Cache-Control: no-cache\r\n"
      "Connection: close\r\n"
      "Transfer-Encoding: chunked\r\n\r\n";
  if (!write_all(client_fd, sse_hdr, std::strlen(sse_hdr))) {
    close(client_fd);
    return;
  }

  std::atomic<bool> send_broken{false};
  auto emit_sse = [&](const nlohmann::json& chunk) {
    if (send_broken.load()) return;
    std::string line = "data: " + chunk.dump() + "\n\n";
    if (!send_chunk(client_fd, line)) {
      send_broken.store(true);
    }
  };

  emit_sse({
      {"id", cid},
      {"object", "chat.completion.chunk"},
      {"created", created},
      {"model", cfg_.model_alias},
      {"choices", {{{"index", 0}, {"delta", {{"role", "assistant"}, {"content", ""}}}, {"finish_reason", nullptr}}}},
  });

  int tc_idx = 0;
  EngineCallbacks cb;
  cb.stream.on_reasoning = [&](const std::string& s) {
    emit_sse({
        {"id", cid},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", cfg_.model_alias},
        {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", s}}}, {"finish_reason", nullptr}}}},
    });
  };
  cb.stream.on_content = [&](const std::string& s) {
    emit_sse({
        {"id", cid},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", cfg_.model_alias},
        {"choices", {{{"index", 0}, {"delta", {{"content", s}}}, {"finish_reason", nullptr}}}},
    });
  };
  cb.stream.on_tool_call = [&](const ParsedToolCall& tc) {
    nlohmann::json delta_tc = {
        {"index", tc_idx++},
        {"id", tc.id},
        {"type", "function"},
        {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}},
    };
    emit_sse({
        {"id", cid},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", cfg_.model_alias},
        {"choices", {{{"index", 0}, {"delta", {{"tool_calls", {delta_tc}}}}, {"finish_reason", nullptr}}}},
    });
  };
  cb.is_aborted = [&]() { return send_broken.load() || is_socket_disconnected(client_fd); };

  GenerateStats st = engine_.generate(greq, cb);
  if (!send_broken.load()) {
    emit_sse({
        {"id", cid},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", cfg_.model_alias},
        {"choices", {{{"index", 0}, {"delta", nlohmann::json::object()}, {"finish_reason", st.finish_reason}}}},
        {"usage", build_usage_json(st)},
        {"timings", build_timings_json(st)},
    });
    send_chunk(client_fd, "data: [DONE]\n\n");
    write_all(client_fd, "0\r\n\r\n", 5);
  }
  close(client_fd);
}

}  // namespace neomind_rkllm
