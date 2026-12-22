# Istmo 1 — Research report

**Research snapshot · 22 December 2026 · Work in progress**

## Abstract

Istmo 1 is a small-hardware foundation-model pretraining experiment that preserves the text-layer layout, recurrent core and sparse routing of an Inkling 2 Mini-derived architecture while scaling the hidden width to 288. On a stock 16 GB M4 Mac mini, the text model reached 37,999,080 scored training tokens and a verified checkpoint at step 149,016. Controlled warm-start comparisons show that reducing the AdamW learning rate from 2e-4 to 1.5e-4 improves two fixed, overlap-screened held-out document panels at matched token count. Precision experiments exposed a reproducible BF16 second-moment decay problem, but candidate fixes did not improve the pre-registered local quality gate. These are interim engineering and optimization results, not evidence of general-purpose model utility or architectural superiority.

## 1. Research question and setup

Can a recurrent mixture-of-experts architecture be trained with its key text mechanisms intact on a single consumer machine? Which changes buy a measurable improvement per token or per elapsed second?

- **Hardware:** Apple M4 Mac mini, 16 GB unified memory. Python + MLX; BF16 model weights and AdamW optimizer state. Batch size 1, sequence length 256, 255 predicted next tokens per update. Recent runtime peaks about 7.52 GB active MLX memory, which excludes other allocations and OS overhead. The trainer caps the MLX cache at 1 GB and guards startup/runtime swap, memory pressure and disk headroom.
- **Architecture:** 513,046,464 text parameters; 24 stored layers, 48 visits after recurrence; core layers 6–17 (zero-indexed) run three times. Hidden size 288, 128 routed experts (top 8), 144 expert width and 3:1 query/KV heads. Every sixth stored layer is full attention; the others use a 1,024-token local window. The pretrained frozen vision tower and input projector are retained but unused during text pretraining. The configured total is 823,045,056 parameters. No general multimodal claim is made.
- **Data:** [HuggingFaceTB/smollm-corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), `fineweb-edu-dedup`, pinned revision `3ba9d605774198c5868892d7a8deda78031a781f`. The final shard `train-00233-of-00234` is held out; the training producer excludes normalized exact-document hashes from the original evaluation set. The decoder uses the inherited tokenizer. Training streams the ordered source rather than materializing the full corpus.
- **Attribution:** model layout and pretrained vision source: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`; implementation adapted from [MLX-VLM](https://github.com/Blaizzy/mlx-vlm) at `502f350`. The public [pretrain-index](https://github.com/Sudhendra/pretrain-index) informed later optimizer hypotheses. Specific experiments here are local, not replications of published optimizer claims.

## 2. Evaluation design

**Packed held-out loss** is mean next-token negative log-likelihood in nats/token on the original fixed pack. It is not training-batch loss. **Bits per byte (BPB)** is total negative log-likelihood divided by ln(2) and scored text bytes on a document panel; lower is better. Document-paired bootstrap intervals summarize the uncertainty of a difference on the given panel, not across training seeds. A positive “gain” is control BPB minus candidate BPB.

The original panel has 140 documents. A secondary fixed panel has a cumulative exclusion mask after exact training-source overlap audits. In the 35M comparison 89 secondary documents remained; in the 38M comparison 83 remained. For each individual contrast both arms use **the identical mask**. Never compare absolute secondary BPB between these differently masked comparisons.

The latest audit matched the 2,832 new ordered training rows (32,099–34,930 inclusive of the pinned source), rebuilt the 64 recorded tail chunk hashes and 1,647 carry tokens, and screened exact normalized document hashes/IDs plus near-duplicate signatures over the scored spans. Six additional secondary documents were excluded (including affected co-packed material), leaving 83. The audit recorded 12,076,850 cap-accounted transport bytes. The original 140 remained unchanged. This improves coverage of the recorded suffix; it is not a proof of global decontamination or a new independent panel.

### Acceptance rule

A replacement must have intact weight/optimizer hashes, exact locally reconstructed next batch, a finite guarded unsaved optimizer update, and positive lower bounds on paired BPB gains in both screened panels. The retained parent remains until these gates pass. Live-source reentry is a separate check from reloading the buffered carry. Only one retained checkpoint is required in steady state, two during promotion; diagnostics save no model tensors. Step and token counts report only durable progress for validated rows.

## 3. Verified progress and matched-rate experiments

| Run | Step | Predicted tokens | AdamW LR | Packed loss | Disposition |
|---|---:|---:|---:|---:|---|
| S22 | 125,488 | 31,999,440 | 3e-4 | 5.461121 | Prior verified parent, superseded |
| S25 | 137,252 | 34,999,260 | 2e-4 | 5.441473 | Prior verified parent, superseded |
| S26 | 149,016 | 37,999,080 | 2e-4 | 5.438348 | Not promoted; matched-budget control |
| S27 | 149,016 | 37,999,080 | 1.5e-4 | 5.425186 | **Verified active parent** |

S25 followed matched 512-update and 1,024-update no-save probes that favored 2e-4 over 3e-4. In the 1,024-update extension, the lower rate improved primary BPB by 0.005833 (95% paired CI 0.004924–0.006557); the secondary panel (92 docs) improved by 0.006283 (0.004932–0.007720), provisional for overlap on the new replay rows. Neither arm wrote weights.

The subsequent S25 durable continuation beat its 32M parent on both overlap-screened panels. S26 and S27 then start from the same S25 parent, consume the same ordered 2,999,820 predicted tokens, and retain the same optimizer moments, data cursor and architecture. The only planned recipe change in S27 is the lower fixed learning rate. The ending data cursor and recent chunk hashes matched. S27 beat both S26 at matched budget and S25 with additional training.

| Contrast | Panel (docs) | Control → candidate BPB | Gain BPB | Paired 95% CI | Docs improved |
|---|---|---|---:|---|---:|
| S25 vs S22 | Original (140) | 1.821121 → 1.814477 | +0.006644 | [0.004215, 0.008491] | 101 |
| S25 vs S22 | Screened secondary (89) | 1.782528 → 1.774255 | +0.008273 | [0.003513, 0.014314] | 66 |
| S27 vs S25 | Original (140) | 1.814477 → 1.809098 | +0.005380 | [0.004243, 0.006589] | 104 |
| S27 vs S25 | Screened secondary (83) | 1.722270 → 1.716348 | +0.005923 | [0.004762, 0.007175] | 68 |
| **S27 vs S26** | **Original (140)** | **1.813481 → 1.809098** | **+0.004384** | **[0.003673, 0.004925]** | **115** |
| **S27 vs S26** | **Screened secondary (83)** | **1.721083 → 1.716348** | **+0.004735** | **[0.004011, 0.005407]** | **75** |

S27's strict local reload reloaded model, optimizer and carry; the next no-save update (step 149,017) had finite loss 4.98827 and changed 1,307 elements in the witnessed query-projection tensor. Peak active MLX allocation was 7.510 GB, no swap growth in that probe. The subsequent S28 continuation separately passed actual live pinned-source reentry at chunk index 149,022 (row 34,931). S28 then completed 160,780 updates / 40,998,900 predicted tokens, with exit code 0 at the planned step limit. Its packed held-out loss worsened from S27's 5.425186 to 5.428927. Its strict local reload passed at step 160,781 (finite loss 4.911893, 805 changed query-projection elements, 7.519 GB peak active MLX allocation, zero swap growth). The corrected offline scorer reproduced the recorded packed loss within 1.78e-9. Despite successful completion and reload, the candidate failed the held-out quality gate.

| S28 vs verified S27 (prior masks; provisional) | Control → candidate BPB | Gain BPB | Paired 95% CI | Docs improved |
|---|---|---:|---|---:|
| Original (140) | 1.809098 → 1.810386 | −0.001288 | [−0.002350, −0.000047] | 64 |
| Prior screened secondary (83) | 1.716348 → 1.716533 | −0.000186 | [−0.001763, +0.001489] | 42 |

The new ordered source suffix (rows 34,931–37,614 inclusive) was **not overlap-audited**, so neither S28 panel is newly screened; the secondary mask is the earlier S27 mask. The original panel's provisional paired interval favored the parent, secondary was inconclusive, and the packed loss worsened. No extra overlap download was warranted for this failed promotion. The candidate's model and optimizer tensors were retired (3,698,607,778 bytes); state, scores and logs were preserved. **S27 is still the sole verified active checkpoint.** A training completion and a resumable save are necessary, not sufficient, conditions for promotion.

S29 is a no-save, matched-trajectory AdamW LR ablation from S27: 1.5e-4 versus 1e-4, 512 optimizer updates / 130,560 predicted tokens per arm, plus a shared 120-second comparison. It is running at the report cutoff; no quality result or later training run is asserted.

## 4. Negative results and numerical investigation

All results here are bounded local warm-start experiments. Positive gains favor the candidate. The primary panel is consistent across listed arms, but the pilots do not constitute an independent replication of final checkpoint results.

| Candidate vs control | Matched budget | Original BPB gain (95% CI) | Decision |
|---|---:|---|---|
| Attention-only Muon vs preserved AdamW | 65,280 tokens | −0.000971 [−0.001768, −0.000385] | Not adopted; slower and worse at fixed token and time budgets |
| Attention AdamW moment reset vs preserved AdamW | 65,280 tokens | −0.044607 [−0.047695, −0.042188] | Strong negative control |
| Attention-only uniform SWA vs raw weights | 65,280 tokens | +0.000384 [0.000046, 0.000809] | Not adopted; smaller than observed raw replay variation |
| FP32 second moment, four expert matrices vs stock | 130,560 tokens | +0.000110 [−0.000174, 0.000476] | Inconclusive; equal-time gain also inconclusive |
| BF16 stochastic-rounded second moment vs stock | 130,560 tokens | −0.001246 [−0.001576, −0.000865] | Not adopted; the numerical repair worsened local quality |

**BF16 optimizer-state decay.** In the local MLX AdamW path, the second moment is stored in BF16 with β₂ = 0.999. With zero incoming gradient, ideal decay after 1,000 updates is 0.999¹⁰⁰⁰ ≈ 0.367695 of the initial state. Starting from 1, deterministic BF16 rounding instead leaves it at 1 because each tiny update rounds back to the same value. Casting an FP32 intermediate back to deterministic BF16 is insufficient. Sampling four actual expert matrices also found no decreases in the selected state elements across the recorded continuation; the sample does not establish behavior for all tensors.

A stochastic-rounding kernel retained BF16 storage and reproduced the intended scalar decay in mean (0.367508 after 1,000 steps versus 0.367695 ideal; 65,536-element deterministic-vector bit parity). Yet the matched 512-update, all-second-moment pilot lost on the original panel, and also worsened on the secondary sensitivity panel. The narrower FP32 storage experiment on four expert gate matrices added 42,467,328 bytes but was inconclusive. The defect is an actionable numerical observation, not yet a superior training recipe. Results are against the preserved warm-start treatment; experiments from scratch, different learning rates, or other optimizer designs remain open.

Other resolved issues included a frozen language-model output head (checkpointed loss captured the weights without returning gradients), router buffers accumulating during evaluation, and a streaming producer removal race. Memory monitoring found system-level reclaim and first-step swap growth even when active MLX peaks looked stable; runs exceeding guard limits were stopped rather than scored as successful. This is why a launch label, a decreasing scalar loss, or a single green memory reading isn't enough to promote a run.

## 5. Reproducibility and evidence

The accompanying [research-results.json](research-results.json) contains the sanitized scalar results and SHA-256 identifiers of selected local evidence files. No tokens, source/evaluation documents, user credentials, or weights are present. File hashes identify the original receipts for future authorized audit; they do not magically reproduce those files.

The local checkout's core implementation consists of `configs/istmo1.json`, `istmo/model.py`, `istmo/pretrain.py`, and the vendored Inkling 2 implementation in `vendor/`. The local trainer supports preparation, profiling, resume tests and training. Actual long-running comparisons used reviewed sprint-specific overlays, so invoking the historical default trainer is **not** an exact reproduction of S27. Exact reproduction requires publishing the corresponding overlay and reviewed audit/replay scripts, dependency versions, frozen evaluation manifest and input tape identities with appropriate licenses. The current repository packet does not include those raw artifacts; no claim of independent reproducibility yet.

For a reader reviewing the numerical results without executing the model, all table values are present in the JSON, including the confidence intervals and source receipt hashes. Selected record identities:
- S25: `2026-12-21-sprint25-durable-replay/overlap-137252/paired-screened.json`.
- S27: `2026-12-21-sprint27-lr15e5-replacement/overlap-149016/paired-screened.json` and `result/audit.json` under that audit directory (row and transport accounting).
- S28: `2026-12-22-sprint28-38m-to-41m-r1/paired-local-scores-corrected/paired-provisional.json`, `strict-reload/run.jsonl`, and `failed-retirement-result.json` under that run directory (provisional paired results, resumability and failed-candidate retirement).
- S24B: `2026-12-20-s24b-lr-extension-r1/paired-lr-result.json`.
- Negative results: respective `2026-12-20-muon-attention-pilot-r2`, `2026-12-20-attention-swa-pilot`, `2026-12-21-fp32-expert-v-pilot`, `2026-12-21-adam-v-stochastic-round-pilot` records.

## 6. Limitations and next research decisions

- **No architecture win yet:** no matched-compute dense or non-recurrent transformer baseline. The honest question is whether preserving this architecture buys quality per Mac-hour at the same budget.
- **Repeated panel reuse:** fixed panels are operationally useful for controlled experiments but repeated selection can overfit them. The overlap mask is not a substitute for independent fresh evaluation.
- **No user-facing capability claim:** early greedy generations remain repetitive. There is no blinded generation/coherence evaluation, broad benchmark suite, multimodal alignment, post-training or serving assessment.
- **Systems scope:** the hardware results refer to one 16 GB Apple M4 and local MLX runs. Active allocation is not system-wide RAM; OS pressure, actual elapsed time and swap matter.
- **Uncertainty:** matched replay does not guarantee bit-identical GPU training; paired document intervals do not measure seed variance. Fresh seeds and independent replication are important before generalizing.

Next, pre-register a genuinely untouched text panel and blinded generation tests (including repetition and exact copying). The primary report [INTELLECT-5-mini: Automating Pretraining Research](https://www.primeintellect.ai/pretraining) (Bakouch, Müller and Goon, 22 December 2026) motivates comparing candidates on a shared, filtered evaluation and reporting compute-normalized comparisons and ablations. That report evaluated 82 checkpoints alongside 27 other base models on its filtered UncheatableEval; Istmo has not implemented or reproduced that benchmark. For Istmo, freeze a shared document mask independently of candidate losses before scoring either arm; do not condition exclusion on a candidate's apparent performance. Build a matched-parameter/active-compute baseline, compare equal token and equal elapsed-time budgets under identical memory guards, and publish controlled wins **and failures**. A 100M-token milestone is a useful operational target, not by itself a scientific success criterion.

The current packet is **work in progress**, not a paper submission, model release, or signed-off reproducibility package.
