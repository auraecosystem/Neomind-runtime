// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include "stream_parser.h"

#include <algorithm>
#include <cstring>
#include <nlohmann/json.hpp>

namespace neomind_rkllm {

namespace {

constexpr const char* kThinkClose = "</think>";
constexpr const char* kToolOpen = "<tool_call>";
constexpr const char* kToolClose = "</tool_call>";
constexpr const char* kArgKeyOpen = "<arg_key>";
constexpr const char* kArgKeyClose = "</arg_key>";
constexpr const char* kArgValOpen = "<arg_value>";
constexpr const char* kArgValClose = "</arg_value>";

size_t utf8_char_len(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c & 0xE0) == 0xC0) return 2;
  if ((c & 0xF0) == 0xE0) return 3;
  if ((c & 0xF8) == 0xF0) return 4;
  return 0;  // invalid leading/continuation byte
}

std::string trim_copy(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
    ++b;
  }
  size_t e = s.size();
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
    --e;
  }
  return s.substr(b, e - b);
}

}  // namespace

std::string Utf8Buffer::push(const std::string& bytes) {
  if (bytes.empty()) {
    return "";
  }
  pending_ += bytes;
  std::string out;
  size_t i = 0;
  while (i < pending_.size()) {
    unsigned char c = static_cast<unsigned char>(pending_[i]);
    size_t len = utf8_char_len(c);
    if (len == 0) {
      // Invalid byte: replace with U+FFFD
      out += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    if (i + len > pending_.size()) {
      break;  // Wait for remaining continuation bytes
    }
    bool valid_cont = true;
    for (size_t k = 1; k < len; ++k) {
      if ((static_cast<unsigned char>(pending_[i + k]) & 0xC0) != 0x80) {
        valid_cont = false;
        break;
      }
    }
    if (!valid_cont) {
      out += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    out.append(pending_, i, len);
    i += len;
  }
  pending_.erase(0, i);
  return out;
}

std::string Utf8Buffer::flush() {
  if (pending_.empty()) {
    return "";
  }
  std::string out;
  for (size_t i = 0; i < pending_.size(); ++i) {
    out += "\xEF\xBF\xBD";
  }
  pending_.clear();
  return out;
}

SparkStreamParser::SparkStreamParser(
    bool start_in_thinking,
    bool parse_tools,
    StreamCallbacks cb,
    bool inline_thinking,
    std::vector<std::string> stops,
    std::function<void()> on_stop_hit)
    : state_(start_in_thinking ? State::Thinking : State::Content),
      parse_tools_(parse_tools),
      inline_thinking_(inline_thinking),
      on_stop_hit_(std::move(on_stop_hit)),
      cb_(std::move(cb)) {
  for (auto& s : stops) {
    if (!s.empty()) {
      max_stop_len_ = std::max(max_stop_len_, s.size());
      stops_.push_back(std::move(s));
    }
  }
}

void SparkStreamParser::feed(const std::string& piece) {
  if (piece.empty() || stop_hit_) {
    return;
  }
  buf_ += piece;
  process();
}

size_t SparkStreamParser::partial_suffix_len(const std::string& buf, const char* tag) {
  const size_t tag_len = std::strlen(tag);
  const size_t max_k = std::min(buf.size(), tag_len - 1);
  for (size_t k = max_k; k > 0; --k) {
    if (buf.compare(buf.size() - k, k, tag, k) == 0) {
      return k;
    }
  }
  return 0;
}

void SparkStreamParser::emit_reasoning(const std::string& raw) {
  if (raw.empty() || stop_hit_) {
    return;
  }
  if (inline_thinking_) {
    if (!emitted_open_think_) {
      emitted_open_think_ = true;
      emit_content("<think>");
    }
    emit_content(raw);
    return;
  }
  if (!cb_.on_reasoning) {
    return;
  }
  std::string valid = utf8_reason_.push(raw);
  if (!valid.empty()) {
    cb_.on_reasoning(valid);
  }
}

void SparkStreamParser::pump_stop_filter(bool is_flush) {
  if (stop_hit_ || stop_buf_.empty()) {
    return;
  }
  if (stops_.empty()) {
    if (cb_.on_content) {
      std::string valid = utf8_content_.push(stop_buf_);
      if (!valid.empty()) {
        cb_.on_content(valid);
      }
    }
    stop_buf_.clear();
    return;
  }

  size_t earliest_pos = std::string::npos;
  for (const auto& st : stops_) {
    size_t pos = stop_buf_.find(st);
    if (pos != std::string::npos && (earliest_pos == std::string::npos || pos < earliest_pos)) {
      earliest_pos = pos;
    }
  }
  if (earliest_pos != std::string::npos) {
    if (earliest_pos > 0 && cb_.on_content) {
      std::string valid = utf8_content_.push(stop_buf_.substr(0, earliest_pos));
      if (!valid.empty()) {
        cb_.on_content(valid);
      }
    }
    stop_buf_.clear();
    buf_.clear();
    stop_hit_ = true;
    if (on_stop_hit_) {
      on_stop_hit_();
    }
    return;
  }

  if (is_flush) {
    if (cb_.on_content) {
      std::string valid = utf8_content_.push(stop_buf_);
      if (!valid.empty()) {
        cb_.on_content(valid);
      }
    }
    stop_buf_.clear();
    return;
  }

  size_t hold = 0;
  for (const auto& st : stops_) {
    hold = std::max(hold, partial_suffix_len(stop_buf_, st.c_str()));
  }
  if (hold < stop_buf_.size()) {
    size_t safe = stop_buf_.size() - hold;
    if (cb_.on_content) {
      std::string valid = utf8_content_.push(stop_buf_.substr(0, safe));
      if (!valid.empty()) {
        cb_.on_content(valid);
      }
    }
    stop_buf_.erase(0, safe);
  }
}

void SparkStreamParser::emit_content(const std::string& raw) {
  if (raw.empty() || stop_hit_) {
    return;
  }
  stop_buf_ += raw;
  pump_stop_filter(false);
}

void SparkStreamParser::parse_and_emit_tool(const std::string& raw_body) {
  size_t name_end = raw_body.find(kArgKeyOpen);
  std::string name = trim_copy(name_end == std::string::npos ? raw_body : raw_body.substr(0, name_end));

  // If the model emitted JSON instead of <arg_key>/<arg_value>, handle that fallback cleanly.
  nlohmann::json args_obj = nlohmann::json::object();
  if (name_end == std::string::npos) {
    std::string trimmed = trim_copy(raw_body);
    if (!trimmed.empty() && trimmed.front() == '{') {
      try {
        auto parsed = nlohmann::json::parse(trimmed);
        if (parsed.is_object() && parsed.contains("name") && parsed["name"].is_string()) {
          name = parsed["name"].get<std::string>();
          if (parsed.contains("arguments") && parsed["arguments"].is_object()) {
            args_obj = parsed["arguments"];
          }
        }
      } catch (...) {
      }
    }
  } else {
    size_t pos = name_end;
    while (pos < raw_body.size()) {
      size_t k0 = raw_body.find(kArgKeyOpen, pos);
      if (k0 == std::string::npos) break;
      k0 += std::strlen(kArgKeyOpen);
      size_t k1 = raw_body.find(kArgKeyClose, k0);
      if (k1 == std::string::npos) break;
      std::string key = raw_body.substr(k0, k1 - k0);

      size_t v0 = raw_body.find(kArgValOpen, k1 + std::strlen(kArgKeyClose));
      if (v0 == std::string::npos) break;
      v0 += std::strlen(kArgValOpen);
      size_t v1 = raw_body.find(kArgValClose, v0);
      if (v1 == std::string::npos) break;
      std::string val_str = raw_body.substr(v0, v1 - v0);

      try {
        args_obj[key] = nlohmann::json::parse(val_str);
      } catch (...) {
        args_obj[key] = val_str;
      }
      pos = v1 + std::strlen(kArgValClose);
    }
  }

  if (name.empty()) {
    emit_content(std::string(kToolOpen) + raw_body + kToolClose);
    return;
  }

  ++tool_count_;
  if (cb_.on_tool_call) {
    ParsedToolCall tc;
    tc.id = "call_rk_" + std::to_string(tool_count_);
    tc.name = std::move(name);
    tc.arguments_json = args_obj.dump();
    cb_.on_tool_call(tc);
  }
}

void SparkStreamParser::process() {
  while (!buf_.empty() && !stop_hit_) {
    if (state_ == State::Thinking) {
      size_t pos = buf_.find(kThinkClose);
      if (pos != std::string::npos) {
        emit_reasoning(buf_.substr(0, pos));
        if (inline_thinking_) {
          if (!emitted_open_think_) {
            emitted_open_think_ = true;
            emit_content("<think>");
          }
          emit_content(kThinkClose);
        } else if (cb_.on_reasoning) {
          std::string rem = utf8_reason_.flush();
          if (!rem.empty()) cb_.on_reasoning(rem);
        }
        buf_.erase(0, pos + std::strlen(kThinkClose));
        state_ = State::Content;
        continue;
      }
      size_t hold = partial_suffix_len(buf_, kThinkClose);
      size_t safe = buf_.size() - hold;
      if (safe > 0) {
        emit_reasoning(buf_.substr(0, safe));
        buf_.erase(0, safe);
      }
      break;
    }

    if (state_ == State::Content) {
      if (!parse_tools_) {
        emit_content(buf_);
        buf_.clear();
        break;
      }
      size_t pos = buf_.find(kToolOpen);
      if (pos != std::string::npos) {
        emit_content(buf_.substr(0, pos));
        buf_.erase(0, pos + std::strlen(kToolOpen));
        state_ = State::ToolBody;
        continue;
      }
      size_t hold = partial_suffix_len(buf_, kToolOpen);
      size_t safe = buf_.size() - hold;
      if (safe > 0) {
        emit_content(buf_.substr(0, safe));
        buf_.erase(0, safe);
      }
      break;
    }

    // State::ToolBody
    size_t pos = buf_.find(kToolClose);
    if (pos != std::string::npos) {
      std::string body = buf_.substr(0, pos);
      buf_.erase(0, pos + std::strlen(kToolClose));
      parse_and_emit_tool(body);
      state_ = State::Content;
      continue;
    }
    break;  // Wait for closing </tool_call>
  }
}

void SparkStreamParser::flush() {
  process();
  if (!buf_.empty() && !stop_hit_) {
    if (state_ == State::Thinking) {
      emit_reasoning(buf_);
    } else if (state_ == State::Content) {
      emit_content(buf_);
    } else if (state_ == State::ToolBody) {
      // Unterminated tool call: emit raw text rather than silently dropping it
      emit_content(std::string(kToolOpen) + buf_);
    }
    buf_.clear();
  }
  if (!stop_hit_) {
    pump_stop_filter(true);
  }
  if (cb_.on_reasoning && !inline_thinking_) {
    std::string rem = utf8_reason_.flush();
    if (!rem.empty()) cb_.on_reasoning(rem);
  }
  if (cb_.on_content) {
    std::string rem = utf8_content_.flush();
    if (!rem.empty()) cb_.on_content(rem);
  }
}

}  // namespace neomind_rkllm
