# Third-Party Notices for neomind-rkllm-server

`neomind-rkllm-server` is licensed under the **Apache License, Version 2.0**
(see `LICENSE`).

## Build-Time / Header-Only Dependencies

1. **airockchip/rknn3-model-zoo** (`rknn3_api.h`, `float16.h`, C++ tokenizer headers/sources)
   - License: Apache License, Version 2.0
   - Source: https://github.com/airockchip/rknn3-model-zoo

2. **nlohmann/json** (`nlohmann/json.hpp`)
   - License: MIT License
   - Source: https://github.com/nlohmann/json

3. **nothings/stb** (`stb_image.h`)
   - License: MIT License / Public Domain
   - Source: https://github.com/nothings/stb

## Dynamic Linking Notice (Target Device OS Libraries)

This distribution archive contains ONLY the clean-room Apache-2.0
`neomind-rkllm-server` binary and notices. It does **NOT** bundle or
redistribute Rockchip proprietary runtime libraries (`librknn3_api.so`,
`librknn3_api_rkcp.so`, or kernel drivers).

At runtime on a Rockchip RKNPU3 device (e.g., RK3572 + RK1828),
`neomind-rkllm-server` dynamically links against the device's pre-installed
vendor SDK libraries (`/usr/lib/librknn3_api.so`, `/userdata/v120/api/librknn3_api.so`,
and `/dev/rknpu3`).
