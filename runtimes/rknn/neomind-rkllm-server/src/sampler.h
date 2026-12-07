// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <cstdint>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#include "float16.h"

namespace neomind_rkllm {

struct SamplingOptions {
  int vocab_size = 0;
  int think_close_id = -1;
  int linefeed_id = -1;
  std::vector<int> eos_ids;
  bool start_in_thinking = true;
  int thinking_budget = 0;  // 0 = unlimited
  int max_new_tokens = 0;   // 0 = unlimited

  float temperature = 0.6f;
  float top_p = 0.85f;
  int top_k = 20;
  float repeat_penalty = 1.0f;
  float freq_penalty = 0.0f;
  float pres_penalty = 0.0f;
  uint64_t seed = 0;

  bool enable_rep_guard = true;
  int veto_period_max = 16;
  int veto_limit = 16;
};

// Custom FP16 logits sampler with per-channel repetition guard and
// deterministic thinking-budget enforcement (`</think>` injection).
class TokenSampler {
 public:
  TokenSampler() = default;
  explicit TokenSampler(const SamplingOptions& opts);

  /// Reset sampler state for a new request while reusing internal scratch buffers.
  void reset(const SamplingOptions& opts);

  // Select next token ID from `vocab_size` FP16 logits.
  int sample(const float16* logits);

  int thinking_tokens() const { return think_tokens_; }
  int total_generated() const { return static_cast<int>(gen_.size()); }
  bool forced_answer_close() const { return forced_answer_close_; }
  int veto_hits() const { return total_veto_hits_; }
  bool guard_triggered() const { return guard_triggered_; }
  const std::vector<int32_t>& generated_tokens() const { return gen_; }

 private:
  bool is_eos(int tok) const;
  bool should_force_close_thinking(int selected) const;
  void enter_answer_channel(bool forced);
  void update_rep_bans();
  int select_from_logits(const float16* logits);

  SamplingOptions opts_;
  std::vector<float> scores_;
  std::vector<std::pair<float, int>> cand_;
  std::vector<float> probs_;
  std::vector<int32_t> gen_;
  std::unordered_map<int, int> token_counts_;
  std::vector<int> banned_;
  std::mt19937 rng_;

  bool in_thinking_ = true;
  bool forced_answer_close_ = false;
  bool guard_triggered_ = false;
  int think_tokens_ = 0;
  size_t channel_start_idx_ = 0;
  int channel_veto_hits_ = 0;
  int total_veto_hits_ = 0;
};

}  // namespace neomind_rkllm
