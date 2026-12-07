// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>

#include "config.h"
#include "rknn_engine.h"

namespace neomind_rkllm {

class HttpServer {
 public:
  HttpServer(const ServerConfig& cfg, RknnEngine& engine);
  ~HttpServer();

  int start();
  void signal_stop();
  void stop();
  void wait_forever();

 private:
  void handle_client(int client_fd);

  ServerConfig cfg_;
  RknnEngine& engine_;
  int listen_fd_ = -1;
  std::atomic<bool> running_{false};
  std::atomic<int> active_conns_{0};
  std::mutex active_mu_;
  std::condition_variable active_cv_;
};

}  // namespace neomind_rkllm
