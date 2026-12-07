// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace neomind_rkllm {

// Lightweight tail repetition-loop detector for device-side sampling mode.
// Operates strictly on generated token IDs inside cb_result without reading logits.
inline bool detect_rep_loop(const std::vector<int32_t>& tokens, size_t start_idx) {
  const size_t len = (tokens.size() > start_idx) ? (tokens.size() - start_idx) : 0;
  if (len < 16) {
    return false;
  }
  const size_t n = tokens.size();
  for (int period = 1; period <= 48; ++period) {
    const int min_reps =
        (period == 1) ? 16 : (period <= 4 ? 8 : (period <= 16 ? 5 : 4));
    const size_t need = static_cast<size_t>(period) * static_cast<size_t>(min_reps);
    if (need > len) {
      continue;
    }
    bool match = true;
    const size_t tail_start = n - static_cast<size_t>(period);
    for (int rep = 1; rep < min_reps; ++rep) {
      const size_t prev_start = n - static_cast<size_t>(rep + 1) * static_cast<size_t>(period);
      for (int i = 0; i < period; ++i) {
        if (tokens[prev_start + static_cast<size_t>(i)] !=
            tokens[tail_start + static_cast<size_t>(i)]) {
          match = false;
          break;
        }
      }
      if (!match) {
        break;
      }
    }
    if (match) {
      return true;
    }
  }
  return false;
}

}  // namespace neomind_rkllm
