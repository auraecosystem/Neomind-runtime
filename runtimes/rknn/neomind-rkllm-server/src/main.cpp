// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "config.h"
#include "http_server.h"
#include "rknn_engine.h"

namespace {

neomind_rkllm::HttpServer* g_srv = nullptr;

void on_signal(int sig) {
  (void)sig;
  if (g_srv) {
    g_srv->signal_stop();
  }
}

void print_usage(const char* prog) {
  std::fprintf(stderr,
               "Usage: %s --model <file.rknn> --weight <file.weight> --tokenizer <file.gguf> "
               "--embed <file.bin> [--rope <file.safetensors>] [--vision <vit.rknn>] [options]\n"
               "  --device-id <id>          RKNN3 device ID or 'native' (default: 0001:11:00.0)\n"
               "  --core-mask <hex>         NPU core mask (default: 0xff, or 0x1 on native)\n"
               "  --vision, --mmproj <file> Optional RKNN3 vision encoder model\n"
               "  --vision-weight <file>    Optional RKNN3 vision encoder weight file\n"
               "  --vision-core-mask <hex>  Vision NPU core mask (default: auto)\n"
               "  --vision-start <tag>      Image start delimiter (default: <image>)\n"
               "  --vision-end <tag>        Image end delimiter (default: </image>)\n"
               "  --vision-content <tag>    Image placeholder token (default: <unk>)\n"
               "  --audio <file.rknn>       Reserved RKNN3 audio encoder model path\n"
               "  --chat-format <mode>      auto|spark|chatml (default: auto)\n"
               "  --sampling-mode <mode>    auto|device|host (default: auto; device + budget/rep guard)\n"
               "  --logits-name <name>      Output logits tensor name (default: auto)\n"
               "  --host <ip>               Listen host (default: 0.0.0.0)\n"
               "  --port <port>             Listen port (default: 8086)\n"
               "  --model-alias, --alias    Model ID returned by /v1/models (default: Spark-X2.6-1.7B)\n"
               "  --ctx, -c, --ctx-size <n> Max context length (default: 65536)\n"
               "  --default-max-tokens, -n  Default completion cap / --n-predict (default: 4096)\n"
               "  --thinking on|off         Default thinking mode (default: on)\n"
               "  --thinking-budget <n>     Default thinking token budget (default: 0 = unlimited)\n"
               "  --reasoning-budget <n>    Alias for --thinking-budget\n"
               "  --reasoning-format <fmt>  deepseek|auto|none (default: deepseek)\n"
               "  --temp <f>                Default temperature (default: 0.6)\n"
               "  --top-p <f>               Default top_p (default: 0.85)\n"
               "  --top-k <n>               Default top_k (default: 20)\n"
               "  --repeat-penalty <f>      Default repeat penalty (default: 1.0)\n"
               "  --api-key <key>           Optional Bearer API key for non-health endpoints\n"
               "  --max-connections <n>     Max concurrent HTTP connections (default: 32)\n"
               "  --max-queue <n>           Max queued generation requests before 503 (default: 8)\n"
               "  -np, --parallel <n>       Slot count hint (accepted, single NPU slot)\n"
               "  --jinja, --no-webui       llama-server compatibility flags (no-op)\n"
               "  --ckpt-start <n>          KV checkpoint start pos (default: 0)\n"
               "  --ckpt-interval <n>       KV checkpoint interval (default: 2048; auto-off <=4GB RAM)\n"
               "  --ckpt-count <n>          Max KV checkpoints (default: 0 = auto)\n"
               "  --min-rewind <n>          Min prefix tokens for checkpoint rewind (default: 0)\n"
               "  --ckpt-overwrite on|off   Tail-overwrite rolling checkpoint slot (default: off)\n"
               "  --kv-direct-rewind on|off Direct align-based KV rewind without checkpoints (default: on)\n"
               "  --kv on|off               Enable token-LCP KV cache reuse (default: on)\n"
               "  --verbose                 Enable verbose engine diagnostics\n"
               "  -v, --version             Print server version and exit\n",
               prog);
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);

  neomind_rkllm::ServerConfig cfg;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto need_val = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing argument for %s\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "-v" || arg == "--version") {
      std::printf("neomind-rkllm-server version: %s (rknn3)\n", neomind_rkllm::kServerVersion);
      return 0;
    } else if (arg == "--model" || arg == "-m") {
      cfg.model_path = need_val(arg.c_str());
    } else if (arg == "--weight") {
      cfg.weight_path = need_val(arg.c_str());
    } else if (arg == "--tokenizer" || arg == "--vocab") {
      cfg.tokenizer_path = need_val(arg.c_str());
    } else if (arg == "--embed") {
      cfg.embed_path = need_val(arg.c_str());
    } else if (arg == "--rope") {
      cfg.rope_safetensors_path = need_val(arg.c_str());
    } else if (arg == "--vision" || arg == "--mmproj") {
      cfg.vision_path = need_val(arg.c_str());
    } else if (arg == "--vision-weight") {
      cfg.vision_weight_path = need_val(arg.c_str());
    } else if (arg == "--vision-core-mask") {
      cfg.vision_core_mask = static_cast<uint32_t>(std::strtoul(need_val(arg.c_str()), nullptr, 0));
    } else if (arg == "--vision-start") {
      cfg.vision_start = need_val(arg.c_str());
    } else if (arg == "--vision-end") {
      cfg.vision_end = need_val(arg.c_str());
    } else if (arg == "--vision-content") {
      cfg.vision_content = need_val(arg.c_str());
    } else if (arg == "--audio") {
      cfg.audio_path = need_val(arg.c_str());
    } else if (arg == "--chat-format") {
      cfg.chat_format = need_val(arg.c_str());
    } else if (arg == "--sampling-mode") {
      cfg.sampling_mode = need_val(arg.c_str());
      if (cfg.sampling_mode != "auto" && cfg.sampling_mode != "device" && cfg.sampling_mode != "host") {
        std::fprintf(stderr, "invalid --sampling-mode '%s' (expected auto|device|host)\n",
                     cfg.sampling_mode.c_str());
        return 2;
      }
    } else if (arg == "--logits-name") {
      cfg.logits_name = need_val(arg.c_str());
    } else if (arg == "--device-id") {
      cfg.device_id = need_val(arg.c_str());
    } else if (arg == "--core-mask") {
      cfg.core_mask = static_cast<uint32_t>(std::strtoul(need_val(arg.c_str()), nullptr, 0));
      cfg.core_mask_explicit = true;
    } else if (arg == "--host") {
      cfg.host = need_val(arg.c_str());
    } else if (arg == "--port") {
      cfg.port = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--model-alias" || arg == "--alias") {
      cfg.model_alias = need_val(arg.c_str());
    } else if (arg == "--ctx" || arg == "-c" || arg == "--ctx-size") {
      cfg.max_context_len = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--default-max-tokens" || arg == "-n" || arg == "--n-predict") {
      cfg.default_max_new_tokens = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--thinking") {
      std::string v = need_val(arg.c_str());
      cfg.default_thinking = (v == "on" || v == "1" || v == "true");
    } else if (arg == "--thinking-budget" || arg == "--reasoning-budget") {
      cfg.default_thinking_budget = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--reasoning-format") {
      cfg.default_reasoning_format = need_val(arg.c_str());
    } else if (arg == "--temp") {
      cfg.default_temp = std::strtof(need_val(arg.c_str()), nullptr);
    } else if (arg == "--top-p") {
      cfg.default_top_p = std::strtof(need_val(arg.c_str()), nullptr);
    } else if (arg == "--top-k") {
      cfg.default_top_k = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--repeat-penalty") {
      cfg.default_repeat_penalty = std::strtof(need_val(arg.c_str()), nullptr);
    } else if (arg == "--api-key") {
      cfg.api_key = need_val(arg.c_str());
    } else if (arg == "--max-connections") {
      cfg.max_connections = std::max(1, std::atoi(need_val(arg.c_str())));
    } else if (arg == "--max-queue") {
      cfg.max_queue = std::max(1, std::atoi(need_val(arg.c_str())));
    } else if (arg == "--verbose") {
      cfg.verbose = true;
    } else if (arg == "-np" || arg == "--parallel") {
      (void)need_val(arg.c_str());
    } else if (arg == "--jinja" || arg == "--no-webui") {
      // Compatibility flags accepted cleanly as no-op.
    } else if (arg == "--ckpt-start") {
      cfg.ckpt_start = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--ckpt-interval") {
      cfg.ckpt_interval = std::atoi(need_val(arg.c_str()));
      cfg.ckpt_interval_explicit = true;
    } else if (arg == "--ckpt-count") {
      cfg.ckpt_count = std::atoi(need_val(arg.c_str()));
      cfg.ckpt_count_explicit = true;
    } else if (arg == "--min-rewind") {
      cfg.min_rewind_tokens = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--ckpt-overwrite") {
      std::string v = need_val(arg.c_str());
      cfg.ckpt_tail_overwrite = (v == "on" || v == "1" || v == "true");
    } else if (arg == "--kv-direct-rewind") {
      std::string v = need_val(arg.c_str());
      cfg.kv_direct_rewind = !(v == "off" || v == "0" || v == "false");
    } else if (arg == "--kv") {
      std::string v = need_val(arg.c_str());
      cfg.kv_enable = !(v == "off" || v == "0" || v == "false");
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      print_usage(argv[0]);
      return 2;
    }
  }

  if (cfg.model_path.empty() || cfg.weight_path.empty() ||
      cfg.tokenizer_path.empty() || cfg.embed_path.empty()) {
    print_usage(argv[0]);
    return 2;
  }

  neomind_rkllm::RknnEngine engine;
  if (engine.init(cfg) != 0) {
    std::fprintf(stderr, "[main] engine init failed\n");
    return 1;
  }

  neomind_rkllm::HttpServer srv(cfg, engine);
  g_srv = &srv;
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  if (srv.start() != 0) {
    engine.shutdown();
    return 1;
  }

  srv.wait_forever();
  std::fprintf(stderr, "[main] shutting down...\n");
  srv.stop();
  g_srv = nullptr;
  engine.shutdown();
  return 0;
}
