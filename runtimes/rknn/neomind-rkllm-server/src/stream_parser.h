// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace neomind_rkllm {

struct ParsedToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct StreamCallbacks {
  std::function<void(const std::string&)> on_reasoning;
  std::function<void(const std::string&)> on_content;
  std::function<void(const ParsedToolCall&)> on_tool_call;
};

// Buffers raw BPE bytes into valid UTF-8 chunks so incremental JSON serialization
// never encounters partial multi-byte characters.
class Utf8Buffer {
 public:
  std::string push(const std::string& bytes);
  std::string flush();

 private:
  std::string pending_;
};

// Incremental parser for Spark-X2.6 output channels:
// - Optional leading thinking channel terminated by </think>
// - Answer channel containing plain text and/or <tool_call>...</tool_call> blocks.
class SparkStreamParser {
 public:
  SparkStreamParser(
      bool start_in_thinking,
      bool parse_tools,
      StreamCallbacks cb,
      bool inline_thinking = false,
      std::vector<std::string> stops = {},
      std::function<void()> on_stop_hit = nullptr);

  void feed(const std::string& piece);
  void flush();

  int tool_call_count() const { return tool_count_; }
  bool in_thinking() const { return state_ == State::Thinking; }
  bool stop_hit() const { return stop_hit_; }

 private:
  enum class State {
    Thinking,
    Content,
    ToolBody,
  };

  void process();
  void emit_reasoning(const std::string& raw);
  void emit_content(const std::string& raw);
  void pump_stop_filter(bool is_flush);
  void parse_and_emit_tool(const std::string& raw_body);

  static size_t partial_suffix_len(const std::string& buf, const char* tag);

  State state_;
  bool parse_tools_;
  bool inline_thinking_;
  bool emitted_open_think_ = false;
  bool stop_hit_ = false;
  std::vector<std::string> stops_;
  size_t max_stop_len_ = 0;
  std::function<void()> on_stop_hit_;
  StreamCallbacks cb_;
  std::string buf_;
  std::string stop_buf_;
  Utf8Buffer utf8_reason_;
  Utf8Buffer utf8_content_;
  int tool_count_ = 0;
};

}  // namespace neomind_rkllm
