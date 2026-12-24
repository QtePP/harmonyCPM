# harmonyCPM

MiniCPM on-device inference for **HarmonyOS NEXT**, packaged as a HAR
(`harmonycpm`) plus a minimal smoke-test app (`entry`).

harmonyCPM wraps the `llama.cpp-omni` runtime and the HarmonyOS NAPI layer
from [OpenBMB/MiniCPM-V-Apps](https://github.com/OpenBMB/MiniCPM-V-Apps)
(`MiniCPM-V-demo-HarmonyOS`, Apache-2.0) and adds a loopback
**OpenAI-compatible HTTP server** so other in-app runtimes (for example the
embedded Node / dsh runtime in [HarmonyGo](https://github.com/QtePP/harmony-go))
can use a local MiniCPM model as an ordinary OpenAI provider.

## Layout

```
llama.cpp-omni/        git submodule (pinned at eefebf4e)
harmonycpm/            HAR module
  Index.ets            public API
  src/main/cpp/        NAPI + CMake (builds libharmonycpm.so, arm64-v8a)
  src/main/ets/engine/ LlamaEngine / TtsEngine / ModelInfo
  src/main/ets/utils/  DownloadManager (HF + ModelScope race, MD5 check)
  src/main/ets/server/ OpenAiServer, ChatTemplateFlattener, ToolCallParser
entry/                 minimal HAP that starts the server on launch
```

## Local OpenAI-compatible server

The server listens **only on `127.0.0.1:4530`**. Port 4517 is the HarmonyGo
dsh bridge and 4518-4521 are used by HarmonyGo `HostBridge`, so do not move it
there.

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/v1/models` | the loaded local model |
| GET | `/health` | `{"status":"ok","model":...,"ready":...}` |
| POST | `/v1/chat/completions` | JSON reply, or SSE when `"stream": true` |

```bash
curl http://127.0.0.1:4530/v1/models
curl http://127.0.0.1:4530/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好"}],"stream":true}'
```

- The native engine is single-stream and stateful (one KV cache, only
  system prompt + user turn APIs). `ChatTemplateFlattener` maps OpenAI
  `messages[]` onto it: if a request extends the conversation already in the
  KV cache, only the new user/tool turns are appended; otherwise the context is
  reset and the history is folded into one user turn.
- The native engine has no tools API. `tools` are described in the system
  prompt, and `ToolCallParser` converts `<tool_call>{"name":...,"arguments":...}</tool_call>`
  output into OpenAI `tool_calls` (`finish_reason: "tool_calls"`).
- Requests are serialized; one model stays loaded at a time.
- Only HTTP/1.1 with `Content-Length` request bodies is supported (no chunked upload).

## Build

Requirements: DevEco Studio with HarmonyOS SDK / NDK (API 26), arm64-v8a device.

```bash
git clone --recursive https://github.com/QtePP/harmonyCPM.git
cd harmonyCPM
ohpm install --all
hvigorw assembleHar     # harmonycpm HAR
hvigorw assembleHap     # demo HAP (needs local signing to be installable)
```

Signing material (`*.p12`, `*.cer`, `*.p7b`) is intentionally not in the repo.
Configure signing locally in DevEco Studio.

Models live in the app sandbox at `files/models/<model-id>/`. The demo loads
the first local GGUF it finds (preferring `minicpm5-2b`).

## HarmonyGo integration (planned)

- Add `harmonycpm` as a HAR dependency of `harmony-go`.
- Add `4530` to `LOCAL_MODEL_PORTS` in HarmonyGo `LocalModel.ets`; the existing
  `llm-pi-ai` local route and `fetch-shim.cjs` then treat the local MiniCPM as
  a provider.
- Use the local model for offline "随身记" extraction into the ontology
  `proposed` queue.

## License

MIT for harmonyCPM code. `llama.cpp-omni` and the migrated demo sources keep
their upstream licenses (llama.cpp MIT, MiniCPM-V-Apps Apache-2.0). Model
weights are governed by their own licenses.
