# Publication readiness

**Status: research packet prepared; code/data/weight release not yet audited.**

The repository currently contains a self-contained research narrative, machine-readable scalar results and a figure. A reader can inspect those without accessing experiment data or a Mac. The development checkout also has local-only training code and operational records; their presence does not grant distribution rights.

## Curated source release checklist

1. Review and explicitly allowlist `pyproject.toml`, `configs/istmo1.json`, the core `istmo/` Python modules, and `vendor/inkling2/` + `vendor/compat.py`. Confirm origin and exact upstream revision; preserve `vendor/LICENSE.mlx-vlm` and verify every vendored dependency's license/notice. Set a root project license only with the author's choice. Check the source model's tokenizer, frozen vision and derivative-weight license separately; code and model weights may have different terms.
2. Review the actual S25 and S27 overlays (`s23_train_overlay.py`), scoped arm, supervisor, parent-pin and strict reload code; the S27 overlap audit and paired scoring code; the S24B LR arm, Muon/SWA pilots and both optimizer-state precision pilots. Extract portable code and explicit arguments into a reviewed reproducibility directory. Do not publish hardcoded local paths, launch credentials, user message identifiers or process-control settings.
3. Pin and document dependency versions (Python, MLX and numerical/data packages) and confirm a clean-environment CPU/static smoke test plus a guarded Mac training smoke test before presenting a run command as independently verified.
4. Review dataset, tokenizer and held-out licenses and provenance. Publish IDs/hashes, mask algorithm, row ranges and metric definitions where permitted, not raw examples. Confirm no held-out text is accidentally exposed in logs, prompts, generation samples or queued token files.
5. Secret/privacy scan the exact allowlisted diff and full proposed git history, including notebooks, dotenv/config, URLs, API keys, authentication tokens, signed URLs and hidden metadata. Run a file-size audit. Confirm source license, data rights, and writer intent before external sharing.
6. Extend this public documentation-only repository with a curated source commit only after the above review. No training source or weights are included in this showcase; a separate review remains necessary before a source or model release.

## Exclude from an initial publication

- `.venv/`, all weight/optimizer/checkpoint tensors, `weights/`, `pretrain/checkpoints*/`, backups, scratch and diagnostic tensors.
- Dataset caches, `pretrain/eval/`, queue contents, raw streams, token sequences, full audit ledgers, unreviewed state JSON, training samples, logs and raw run directories.
- Local-only `swanlog/`, stream hardware/OBS details, credentials, unpublished personal learning/blog transcripts, user-specific handoff files and identifiers.
- Any generated media, upstream source or assets whose distribution permissions have not been independently checked.

Keep local records intact. For a public packet, select the five research documentation files explicitly rather than running `git add .`. The [research report](RESEARCH-REPORT.md) and [scalar evidence](research-results.json) disclose limitations and evidence scope, not raw data or unpublished artifacts.

## Reviewer path

Start at [README](../README.md), then read the matched-budget result, numerical finding and next-test proposal in the [research report](RESEARCH-REPORT.md). Inspect [research-results.json](research-results.json) for numeric values and original receipt fingerprints. At this cutoff the verified checkpoint is S36 (41M); S28 was rejected, S29–S34 are completed or stopped no-save diagnostics, S35 completed positive screening on three fixed panels without saving weights, and S36 completed a durable 41M candidate with three positive common-mask paired intervals and strict no-save reload. S36 was initially quarantined. The later 21,783-row historical overlap audit and recomputed three-panel paired gate passed; S36 is now the verified active parent and S27's superseded tensors were retired. S37 completed its native control but the second arm initially hit a supervisor false conflict. S37R1 fixed admission and passed forward parity, then stopped on the first sampled core gradient check. S38 measured a topology-preserving candidate before updates; it still failed the original tolerance, and native replay showed smaller numerical variation. No bypass adopted, no compute-efficiency verdict. S39 completed two native matched LR arms, with all statistical gains favoring lower LR but the primary practical threshold missed; no save or promotion. S40 completed a disjoint-window LR replication; incremental gains on all three reused panels were inconclusive. No learning-rate adoption or new checkpoint. The 41M historical overlap hold has since cleared under documented source-row screening criteria; independent evaluation and release review are still outstanding. Refer to the sprint ledger and scalar evidence for disposition and evaluation limitations. This repository is a public documentation-only research showcase; there is no weight release, code release, or independent reproduction.
