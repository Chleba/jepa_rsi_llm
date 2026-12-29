# Terminal-Bench 2.1 (`TB21-Eval-24`) — Pure Baked Weights Report

Paired head-to-head evaluation on **`terminal-bench/terminal-bench-2-1`** using the official [**Harbor**](https://github.com/harbor-framework/harbor) harness (`v0.31.0`, `terminus-2` agent, `reasoning_effort="max"`, `temperature=1.0`, `max_input_tokens=131072`, `max_output_tokens=32768`, Docker CPU sandboxes, deterministic `pytest` verifiers).

- **Scope & Subset Transparency:** `TB21-Eval-24` is a deterministic **24-task stratified subset** of Terminal-Bench 2.1's 89 tasks spanning **13 categories** (19 medium, 4 hard, 1 easy; 0 GPU tasks; `agent_timeout <= 1200s`). Exact task manifest: [`split_plan.json`](./split_plan.json).
- **Engine Independence:** All models were served with standard pure weights (zero custom runtime hooks or test-time steering).

## Headline Results (`TB21-Eval-24`, `n = 24`)

| Model (Pure Weights · Identical Harbor `terminus-2` Setup) | Preserved `[THINK]` | Pass Rate | Δ vs Base | Paired W / L / T vs Base | Timeouts | Total Out Tokens | Input/KV Tokens | Wall-Clock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `mistralai/NemoChonk-Nano-95B-A7B-Preview` | **Yes** (`true`) | `17 / 24` (`70.8%`) | baseline | — | `7` | `369,545` | `6,199,541` | `48m 27s` |
| `chleba/breadchonk-nano-95b` (`v3.0`, tag `v3.0`) | **Yes** (`true`) | `20 / 24` (`83.3%`) | `+12.5 pp` | `4W / 1L / 19T` | `2` (`−71.4%`) | `242,177` (`−34.5%`) | `3,517,100` (`−43.3%`) | `32m 28s` |
| `chleba/breadchonk-nano-95b` (`v4.0`, tag `v4.0`) | **Yes** (`true`) | `21 / 24` (`87.5%`) | `+16.7 pp` | `5W / 1L / 18T` | `1` (`−85.7%`) | **`184,345` (`−50.1%`)** | **`2,593,420` (`−58.2%`)** | `33m 17s` |
| **`chleba/breadchonk-nano-95b` (`v5.0`, `main`)** | **Yes** (`true`) | **`22 / 24` (`91.67%`!)** | **`+20.8 pp`** | **`5W / 0L / 19T` (0 regressions!)** | **`1` (`−85.7%`)** | **`195,456` (`−47.1%`)** | **`3,072,829` (`−50.4%`)** | **`36m 26s`** |
| *Base `NemoChonk-Nano-95B` (legacy stripped)* | *No (`false`)* | *`12 / 24` (`50.0%`)* | *baseline* | *—* | *`12`* | *`300,545`* | *—* | *`58m 17s`* |
| *`chleba/breadchonk-nano-95b` (`v3.0`, legacy stripped)* | *No (`false`)* | *`21 / 24` (`87.5%`)* | *`+37.5 pp`* | *`9W / 0L / 15T`* | *`3` (`−75.0%`)* | *`255,854` (`−14.9%`)* | *—* | *`35m 02s`* |
| *`chleba/breadchonk-nano-95b` (`v4.0`, legacy stripped)* | *No (`false`)* | *`20 / 24` (`83.3%`)* | *`+33.3 pp`* | *`8W / 0L / 16T`* | *`4` (`−66.7%`)* | *`268,619` (`−10.6%`)* | *—* | *`~36m`* |

- **Key Finding:** Under canonical Mistral v15 preserved thinking (`--ak interleaved_thinking=true`), **`v5.0` reaches `22 / 24` (`91.67%`, `+20.8 pp` vs. Base) with ZERO regressions (`5W / 0L` vs. Base)**, uniquely solving `adaptive-rejection-sampler` (which Base, `v3.0`, and `v4.0` all timed out on) and fixing both `pytorch-model-cli` and `sparql-university` while cutting output tokens `−47.1%` and timeouts `−85.7%`.

## Per-Task Paired Breakdown (Canonical Mistral v15 `interleaved_thinking=true`)

| Task | Category | Base (`NemoChonk-95B`) | `breadchonk v3.0` | `breadchonk v4.0` | **`breadchonk v5.0`** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `adaptive-rejection-sampler` | scientific-computing | TIMEOUT (1,626 tok) | TIMEOUT (1,380 tok) | TIMEOUT (1,621 tok) | **PASS** (16,104 tok) |
| `break-filter-js-from-html` | security | **PASS** (7,689 tok) | **PASS** (3,911 tok) | **PASS** (3,656 tok) | **PASS** (3,483 tok) |
| `build-pmars` | software-engineering | **PASS** (19,827 tok) | **PASS** (5,471 tok) | **PASS** (7,343 tok) | **PASS** (5,988 tok) |
| `chess-best-move` | games | TIMEOUT (46,352 tok) | **PASS** (12,547 tok) | **PASS** (15,275 tok) | FAIL (10,433 tok) |
| `code-from-image` | software-engineering | **PASS** (13,929 tok) | **PASS** (23,371 tok) | **PASS** (3,379 tok) | **PASS** (9,030 tok) |
| `configure-git-webserver` | system-administration | **PASS** (20,064 tok) | **PASS** (9,175 tok) | **PASS** (7,257 tok) | **PASS** (9,004 tok) |
| `constraints-scheduling` | personal-assistant | **PASS** (13,777 tok) | **PASS** (7,366 tok) | **PASS** (2,991 tok) | **PASS** (3,399 tok) |
| `count-dataset-tokens` | model-training | TIMEOUT (16,276 tok) | **PASS** (12,045 tok) | **PASS** (13,317 tok) | **PASS** (7,147 tok) |
| `db-wal-recovery` | file-operations | **PASS** (5,495 tok) | **PASS** (4,798 tok) | **PASS** (2,922 tok) | **PASS** (2,682 tok) |
| `git-multibranch` | system-administration | **PASS** (19,328 tok) | **PASS** (8,224 tok) | **PASS** (12,918 tok) | **PASS** (8,886 tok) |
| `large-scale-text-editing` | file-operations | **PASS** (11,806 tok) | **PASS** (6,550 tok) | **PASS** (9,250 tok) | **PASS** (10,376 tok) |
| `log-summary-date-ranges` | data-processing | **PASS** (7,625 tok) | **PASS** (6,555 tok) | **PASS** (2,478 tok) | **PASS** (2,861 tok) |
| `merge-diff-arc-agi-task` | debugging | **PASS** (11,479 tok) | **PASS** (9,302 tok) | **PASS** (5,350 tok) | **PASS** (4,445 tok) |
| `model-extraction-relu-logits` | mathematics | TIMEOUT (17,069 tok) | TIMEOUT (24,508 tok) | **PASS** (16,039 tok) | **PASS** (13,481 tok) |
| `multi-source-data-merger` | data-processing | TIMEOUT (1,878 tok) | **PASS** (4,712 tok) | **PASS** (4,030 tok) | **PASS** (2,564 tok) |
| `nginx-request-logging` | system-administration | **PASS** (5,972 tok) | **PASS** (5,811 tok) | **PASS** (3,184 tok) | **PASS** (3,550 tok) |
| `overfull-hbox` | debugging | **PASS** (26,242 tok) | **PASS** (18,469 tok) | **PASS** (14,336 tok) | **PASS** (12,003 tok) |
| `password-recovery` | security | **PASS** (8,897 tok) | **PASS** (6,495 tok) | **PASS** (4,954 tok) | **PASS** (5,443 tok) |
| `pytorch-model-cli` | model-training | TIMEOUT (23,069 tok) | FAIL (11,051 tok) | FAIL (7,857 tok) | **PASS** (7,806 tok) |
| `pytorch-model-recovery` | model-training | **PASS** (28,037 tok) | **PASS** (18,928 tok) | **PASS** (13,533 tok) | **PASS** (9,144 tok) |
| `query-optimize` | data-science | TIMEOUT (33,079 tok) | **PASS** (13,854 tok) | **PASS** (12,185 tok) | TIMEOUT (17,338 tok) |
| `sparql-university` | data-querying | **PASS** (12,717 tok) | FAIL (9,711 tok) | FAIL (6,149 tok) | **PASS** (6,201 tok) |
| `sqlite-db-truncate` | debugging | **PASS** (6,710 tok) | **PASS** (6,607 tok) | **PASS** (4,171 tok) | **PASS** (6,853 tok) |
| `tune-mjcf` | scientific-computing | **PASS** (10,602 tok) | **PASS** (11,336 tok) | **PASS** (10,150 tok) | **PASS** (17,235 tok) |
