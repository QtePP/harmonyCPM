# harmonyCPM Pure-Logic Tests

Node-runnable unit tests for the pure ArkTS/TypeScript server modules (no HarmonyOS device or `@kit.*` runtime required):

- `harmonycpm/src/main/ets/server/ChatTemplateFlattener.ets`
- `harmonycpm/src/main/ets/server/ToolCallParser.ets`
- `harmonycpm/src/main/ets/server/MemoExtractor.ets`
- `harmonycpm/src/main/ets/server/HttpFraming.ets`

## Requirements

- Node.js 22.13+ / 24+ / 25+ (uses built-in `node:module` `stripTypeScriptTypes`, zero npm dependencies).

## Run

From the repository root:

```bash
node tests/run.mjs
```
