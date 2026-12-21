# Coding agent tool experiments

MoEShift exposes five tools to the model (`read`, `search`, `edit`, `write`, and `bash`). The `search` tool already wraps `/usr/bin/grep`, but Qwen4 sometimes runs `grep` through `bash` for the same lookup. The experiments below test how naming, instructions, and a few small capabilities affect tool selection and end-to-end task cost on the local Qwen4-35B-A3B GSQ-RCO IQ3_XXS model.

Qwen Code's main CLI exposes `grep_search` and its 1.0 preview exposes `Grep`. Both steer the model toward dedicated search in their instructions. The main search schema offers a regex, a path, a filename glob, and a result limit. The preview adds search output modes and context lines. Both have a separate `Glob` tool for filename discovery. These observations come from a source review at revision `319c1255`. [Main tool names](https://github.com/QwenLM/qwen-code/blob/319c12554ff6ae198c36224c6da71dd0dfb821e2/packages/core/src/tools/tool-names.ts#L22-L29) · [Main search declaration](https://github.com/QwenLM/qwen-code/blob/319c12554ff6ae198c36224c6da71dd0dfb821e2/packages/core/src/tools/ripGrep.ts#L719-L758) · [Preview search and glob schemas](https://github.com/QwenLM/qwen-code/blob/319c12554ff6ae198c36224c6da71dd0dfb821e2/packages/harness/core/src/tools/definitions/model-family-sets/core-tool-set.ts#L263-L367)

## Experiments

1. **Rename `search`.** Compare `search`, `grep`, `grep_search`, and `Grep`, exposing one name per run. Keep the prompt, description, arguments, backend, and output identical. Measure the first search choice and how often `bash` is used for content search.
2. **Add one routing sentence.** With the original tool names, add “Use `search` for text in files, `read` for known paths, and `bash` for tests, builds, and other terminal commands.” Then combine it with the best name from experiment 1. Measure the effect of wording alone and with the name change.
3. **Document existing search arguments.** Describe `pattern` as an extended regular expression and `path` as an optional file or directory that defaults to `.`. Put the explanation in the schema. Count invalid patterns, overly broad searches, and retries.
4. **Show one worked example.** Give the model a symbol search scoped to a directory, followed by a short `read` around the returned line. Measure follow-up calls and total tokens, including the cost of the example itself.
5. **Add a filename filter.** Give `search` an optional `glob` parameter while keeping the existing result cap. Use a mixed-language fixture with generated files that contain the same symbol as the source. Measure shell searches using `--include` or `-g`, irrelevant hits, and prefill tokens.
6. **Return a little context around matches.** Try one optional `context` integer that returns surrounding lines under the existing output budget. Measure follow-up reads, tool-result bytes, and whether the agent finds the correct edit site.
7. **Offer paths-only search results.** Try an opt-in `files_only` boolean and keep matching lines as the default. Use a task that must locate every affected file, with repeated matches in some files. Measure result bytes and the fraction of relevant files found.
8. **Make ranged reads easier.** First document the one-based `offset` and the `limit` on `read`. Then test numbered output as a separate variant. Measure duplicate or overlapping reads, prefill tokens, and exact-match edit failures caused by copying line prefixes.
9. **Add filename discovery.** Try `glob(pattern, path?)` with a capped list of workspace-relative paths and a clear truncation notice. Use a fixture where the filename or pattern is known but the directory is unknown. Measure displaced `find` and `ls` calls, turns spent locating the file, and the prompt cost of the extra schema.

## Measurement

Start with the name and routing tests. Reuse the [five coding tasks and hidden checks](../benchmarks/agent-tasks/), then add focused fixtures for cross-file symbol discovery, noisy search results, and unknown file locations. Interleave repeated baseline and variant runs with the same model, server configuration, thinking budget, shell approval settings, and starting cache conditions. Use fresh fixture copies for each run.

The [benchmark runner](../benchmarks/agent-tasks.py) already records task correctness, request counts, prefill and generated tokens, and wall time. Add per-call observations for the first discovery tool, shell commands used for search, tool errors and retries, and bytes returned to the model. Compare task pass rates first, then compare costs on tasks both variants complete. A higher share of dedicated tool calls is useful when it saves tokens, turns, time, or approval prompts while preserving correctness.

## Decisions

| Experiment | Decision |
|---|---|
| 1. Rename `search` | Rejected |
| 2. Add one routing sentence | Rejected |
| 3. Document existing search arguments | Rejected |
| 4. Show one worked example | Rejected |
| 5. Add a filename filter | Rejected |
| 6. Return a little context around matches | Rejected |
| 7. Offer paths-only search results | Rejected |
| 8. Make ranged reads easier | Accepted for argument descriptions. Numbered output rejected. |
| 9. Add filename discovery | Rejected |

The schema-only variant passed all five original coding tasks.
