# neomind-rkllm-server

Clean-room, source-available (**CamThink NeoMind RKNN3 Runtime License**) lightweight OpenAI-compatible HTTP inference server for **Rockchip RKNN3 / RK1828** NPU accelerators, tailored for **NeoMind** and **Spark-X2.6** models (`64K` context).

## Features

- **OpenAI Endpoints**: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE and non-streaming JSON).
- **Spark-X2.6 Tool Calling**: Formats `tools` / `tool_choice` and incrementally parses `<tool_call>...<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>` into OpenAI `tool_calls`.
- **Thinking Channel & Budget Control**: Splits `<think>...</think>` into `reasoning_content` / `content` (`UTF-8`-safe streaming) and enforces `reasoning_budget` / `thinking_budget` by cleanly closing `</think>` on budget exhaustion.
- **Token-Level Prefix KV Cache**: Uses exact token longest-common-prefix (LCP) matching against NPU resident tokens (`RKNN3_LLM_INPUT_TOKEN` + `RKNN3_KVCACHE_POLICY_SAVE_CHECKPOINT` + `RKNN3_KVCACHE_KEEP_N_TOKENS`) for exact tail continuation and aligned checkpoint rewind.
- **`cache_prompt: false` Support**: Isolates auxiliary/non-cached calls cleanly without polluting cached session metadata.

## Build

Host unit tests (no RKNN3 SDK required for core components):
```bash
cmake -S . -B build-host -DBUILD_SERVER=OFF -DRKNN3_MODEL_ZOO=/path/to/rknn3-model-zoo
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
```

Target `linux/arm64` build:
```bash
cmake -S . -B build-arm64 -DCMAKE_BUILD_TYPE=Release -DRKNN3_MODEL_ZOO=/path/to/rknn3-model-zoo
cmake --build build-arm64 -j
```

## Run on RK3572 + RK1828

```bash
LD_LIBRARY_PATH=/userdata/v120/api ./neomind-rkllm-server \
  --model Spark-X2.6-1.7B-65536.rknn \
  --weight Spark-X2.6-1.7B-65536.weight \
  --tokenizer Spark-X2.6-1.7B-rk1828.tokenizer.gguf \
  --embed Spark-X2.6-1.7B-rk1828.embed.bin \
  --rope Spark-X2.6-1.7B-65536.safetensors \
  --device-id 0001:11:00.0 --core-mask 0xff --ctx 65536 \
  --host 0.0.0.0 --port 8086 --model-alias Spark-X2.6-1.7B \
  --ckpt-start 0 --ckpt-interval 2048
```

## License

`neomind-rkllm-server` is licensed under the **CamThink NeoMind RKNN3 Runtime License** (see [`LICENSE`](LICENSE)).

- **Permitted**: Commercial and non-commercial use on official **CamThink hardware**; non-commercial learning, academic research, and evaluation on other hardware.
- **Restricted**: Any **commercial use**, OEM/ODM bundling, redistribution, or production deployment on **non-CamThink hardware** is prohibited without prior written authorization from **CamThink** (`https://www.camthink.ai`).
