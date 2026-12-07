// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <string>

#include "config.h"
#include "rknn_engine.h"

namespace neomind_rkllm {

class HttpServer {
 public:
  HttpServer(const ServerConfig& cfg, RknnEngine& engine);
  ~HttpServer();

  int start();
  void stop();
  void wait_forever();

 private:
  void handle_client(int client_fd);

  ServerConfig cfg_;
  RknnEngine& engine_;
  int listen_fd_ = -1;
  std::atomic<bool> running_{false};
};

}  // namespace neomind_rkllm
