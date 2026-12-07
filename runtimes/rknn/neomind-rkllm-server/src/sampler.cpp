// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include "sampler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace neomind_rkllm {

namespace {

#if !(defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE))
const std::array<float, 65536>& fp16_lut() {
  static const auto lut = []() {
    std::array<float, 65536> tbl{};
    for (uint32_t bits = 0; bits < 65536; ++bits) {
      uint16_t raw = static_cast<uint16_t>(bits);
      float16 f16{};
      std::memcpy(&f16, &raw, sizeof(f16));
      float val = fp16_to_fp32(f16);
      tbl[bits] = std::isfinite(val) ? val : -std::numeric_limits<float>::infinity();
    }
    return tbl;
  }();
  return lut;
}
#endif

inline float read_fp16_as_f32(const float16* logits, int i) {
  uint16_t bits = 0;
  std::memcpy(&bits, &logits[i], sizeof(bits));
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
  __fp16 h{};
  std::memcpy(&h, &bits, sizeof(h));
  float val = static_cast<float>(h);
  return std::isfinite(val) ? val : -std::numeric_limits<float>::infinity();
#else
  return fp16_lut()[bits];
#endif
}

}  // namespace

TokenSampler::TokenSampler(const SamplingOptions& opts) {
  reset(opts);
}

void TokenSampler::reset(const SamplingOptions& opts) {
  opts_ = opts;
  rng_.seed(opts.seed != 0 ? static_cast<uint32_t>(opts.seed) : std::random_device{}());
  gen_.clear();
  token_counts_.clear();
  banned_.clear();
  cand_.clear();
  probs_.clear();
  in_thinking_ = opts.start_in_thinking;
  forced_answer_close_ = false;
  guard_triggered_ = false;
  think_tokens_ = 0;
  channel_start_idx_ = 0;
  channel_veto_hits_ = 0;
  total_veto_hits_ = 0;
}

bool TokenSampler::is_eos(int tok) const {
  for (int e : opts_.eos_ids) {
    if (tok == e) return true;
  }
  return false;
}

void TokenSampler::enter_answer_channel(bool forced) {
  in_thinking_ = false;
  if (forced) {
    forced_answer_close_ = true;
  }
  channel_start_idx_ = gen_.size();
  banned_.clear();
  channel_veto_hits_ = 0;
}

void TokenSampler::update_rep_bans() {
  banned_.clear();
  if (!opts_.enable_rep_guard) {
    return;
  }
  const int n = static_cast<int>(gen_.size());
  const int base = static_cast<int>(channel_start_idx_);
  for (int period = 1; period <= opts_.veto_period_max; ++period) {
    if (3 * period > n - base) {
      break;
    }
    bool repeated = true;
    for (int i = 0; i < period; ++i) {
      if (gen_[n - 1 - i] != gen_[n - 1 - period - i] ||
          gen_[n - 1 - i] != gen_[n - 1 - 2 * period - i]) {
        repeated = false;
        break;
      }
    }
    if (repeated) {
      banned_.push_back(gen_[n - period]);
      ++channel_veto_hits_;
      ++total_veto_hits_;
      break;
    }
  }
  if (opts_.linefeed_id >= 0 && n - base >= 4) {
    int run = 0;
    for (int i = n - 1; i >= base && gen_[i] == opts_.linefeed_id; --i) {
      ++run;
    }
    if (run >= 4) {
      banned_.push_back(opts_.linefeed_id);
      ++channel_veto_hits_;
      ++total_veto_hits_;
    }
  }
  if (channel_veto_hits_ > opts_.veto_limit) {
    guard_triggered_ = true;
  }
}

bool TokenSampler::should_force_close_thinking(int selected) const {
  if (!in_thinking_ || opts_.think_close_id < 0) {
    return false;
  }
  if (selected == opts_.think_close_id) {
    return false;  // Model chose </think> naturally
  }
  if (guard_triggered_) {
    return true;
  }
  if (is_eos(selected)) {
    return true;
  }
  if (opts_.thinking_budget > 0 && think_tokens_ >= opts_.thinking_budget) {
    return true;
  }
  if (opts_.max_new_tokens > 0) {
    int reserve = std::min(48, std::max(8, opts_.max_new_tokens / 8));
    if (reserve * 2 > opts_.max_new_tokens) {
      reserve = opts_.max_new_tokens / 2;
    }
    if (static_cast<int>(gen_.size()) >= opts_.max_new_tokens - reserve) {
      return true;
    }
  }
  return false;
}

int TokenSampler::select_from_logits(const float16* logits) {
  const int v = opts_.vocab_size;
  if (!logits || v <= 0) {
    return 0;
  }
  static_assert(sizeof(float16) == 2, "float16 must be 2 bytes");

  const bool need_penalties =
      (opts_.repeat_penalty > 1.0f || opts_.freq_penalty != 0.0f || opts_.pres_penalty != 0.0f);
  const bool need_scores_buf = need_penalties || !banned_.empty();

  // Fast greedy scan when no penalties or bans modify scores.
  if ((opts_.temperature <= 0.0f || opts_.top_k == 1) && !need_scores_buf) {
    int best = 0;
    float best_v = read_fp16_as_f32(logits, 0);
    for (int i = 1; i < v; ++i) {
      float val = read_fp16_as_f32(logits, i);
      if (val > best_v) {
        best_v = val;
        best = i;
      }
    }
    return best;
  }

  // Fast single-pass Top-K heap scan without materializing a 512 KB scores buffer.
  cand_.clear();
  if (!need_scores_buf && opts_.top_k > 0 && opts_.top_k < v) {
    const size_t k = static_cast<size_t>(opts_.top_k);
    cand_.reserve(k);
    auto min_cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
      return a.first > b.first;
    };
    for (int i = 0; i < v; ++i) {
      float s = read_fp16_as_f32(logits, i);
      if (cand_.size() < k) {
        cand_.emplace_back(s, i);
        if (cand_.size() == k) {
          std::make_heap(cand_.begin(), cand_.end(), min_cmp);
        }
      } else if (s > cand_.front().first) {
        std::pop_heap(cand_.begin(), cand_.end(), min_cmp);
        cand_.back() = {s, i};
        std::push_heap(cand_.begin(), cand_.end(), min_cmp);
      }
    }
    std::sort(cand_.begin(), cand_.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                return a.first > b.first;
              });
  } else {
    if (scores_.size() < static_cast<size_t>(v)) {
      scores_.resize(static_cast<size_t>(v));
    }
    for (int i = 0; i < v; ++i) {
      scores_[static_cast<size_t>(i)] = read_fp16_as_f32(logits, i);
    }

    if (need_penalties) {
      for (const auto& kv : token_counts_) {
        int id = kv.first;
        int cnt = kv.second;
        if (id < 0 || id >= v || cnt <= 0) continue;
        float& s = scores_[static_cast<size_t>(id)];
        if (!std::isfinite(s)) continue;
        if (opts_.repeat_penalty > 1.0f) {
          s = (s > 0.0f) ? (s / opts_.repeat_penalty) : (s * opts_.repeat_penalty);
        }
        if (opts_.freq_penalty != 0.0f) {
          s -= opts_.freq_penalty * static_cast<float>(cnt);
        }
        if (opts_.pres_penalty != 0.0f) {
          s -= opts_.pres_penalty;
        }
      }
    }

    for (int b : banned_) {
      if (b >= 0 && b < v) {
        scores_[static_cast<size_t>(b)] = -std::numeric_limits<float>::infinity();
      }
    }

    if (opts_.temperature <= 0.0f || opts_.top_k == 1) {
      int best = 0;
      float best_v = scores_[0];
      for (int i = 1; i < v; ++i) {
        float val = scores_[static_cast<size_t>(i)];
        if (val > best_v) {
          best_v = val;
          best = i;
        }
      }
      return best;
    }

    if (opts_.top_k > 0 && opts_.top_k < v) {
      const size_t k = static_cast<size_t>(opts_.top_k);
      cand_.reserve(k);
      auto min_cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first;
      };
      for (int i = 0; i < v; ++i) {
        float s = scores_[static_cast<size_t>(i)];
        if (cand_.size() < k) {
          cand_.emplace_back(s, i);
          if (cand_.size() == k) {
            std::make_heap(cand_.begin(), cand_.end(), min_cmp);
          }
        } else if (s > cand_.front().first) {
          std::pop_heap(cand_.begin(), cand_.end(), min_cmp);
          cand_.back() = {s, i};
          std::push_heap(cand_.begin(), cand_.end(), min_cmp);
        }
      }
      std::sort(cand_.begin(), cand_.end(),
                [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                  return a.first > b.first;
                });
    } else {
      // Nucleus-only path (top_k <= 0): keep only logits within 16 nats of max_raw after scaling.
      float max_raw = scores_[0];
      for (int i = 1; i < v; ++i) {
        if (scores_[static_cast<size_t>(i)] > max_raw) {
          max_raw = scores_[static_cast<size_t>(i)];
        }
      }
      if (!std::isfinite(max_raw)) {
        return 0;
      }
      const float cutoff = max_raw - 16.0f * opts_.temperature;
      for (int i = 0; i < v; ++i) {
        float s = scores_[static_cast<size_t>(i)];
        if (s >= cutoff) {
          cand_.emplace_back(s, i);
        }
      }
      std::sort(cand_.begin(), cand_.end(),
                [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                  return a.first > b.first;
                });
    }
  }

  if (cand_.empty() || !std::isfinite(cand_[0].first)) {
    return cand_.empty() ? 0 : cand_[0].second;
  }

  const float inv_temp = 1.0f / opts_.temperature;
  const float max_s = cand_[0].first * inv_temp;
  probs_.resize(cand_.size());
  float sum = 0.0f;
  size_t valid_n = 0;
  for (size_t i = 0; i < cand_.size(); ++i) {
    float raw_s = cand_[i].first;
    if (!std::isfinite(raw_s)) break;
    float p = std::exp(raw_s * inv_temp - max_s);
    probs_[i] = p;
    sum += p;
    ++valid_n;
  }
  if (valid_n == 0 || sum <= 0.0f) {
    return cand_[0].second;
  }
  probs_.resize(valid_n);
  for (float& p : probs_) {
    p /= sum;
  }

  size_t keep_n = probs_.size();
  if (opts_.top_p > 0.0f && opts_.top_p < 1.0f) {
    float cum = 0.0f;
    for (size_t i = 0; i < probs_.size(); ++i) {
      cum += probs_[i];
      if (cum >= opts_.top_p && i + 1 < probs_.size()) {
        keep_n = i + 1;
        break;
      }
    }
  }

  std::discrete_distribution<size_t> dist(probs_.begin(),
                                          probs_.begin() + static_cast<std::ptrdiff_t>(keep_n));
  return cand_[dist(rng_)].second;
}

int TokenSampler::sample(const float16* logits) {
  update_rep_bans();
  int tok = select_from_logits(logits);

  if (in_thinking_) {
    if (should_force_close_thinking(tok)) {
      tok = opts_.think_close_id;
      gen_.push_back(tok);
      ++token_counts_[tok];
      guard_triggered_ = false;
      enter_answer_channel(true);
      return tok;
    }
    if (tok == opts_.think_close_id) {
      gen_.push_back(tok);
      ++token_counts_[tok];
      enter_answer_channel(false);
      return tok;
    }
    ++think_tokens_;
    gen_.push_back(tok);
    ++token_counts_[tok];
    return tok;
  }

  if (guard_triggered_ && !opts_.eos_ids.empty()) {
    tok = opts_.eos_ids[0];
  }
  gen_.push_back(tok);
  ++token_counts_[tok];
  return tok;
}

}  // namespace neomind_rkllm
