# Checkpoint durability and report reproduction

Prepared 20261201-210756 on tom/work at d75d720. Paths below are relative to the experiment repository. Start with git status and inspect both git diff and git diff HEAD for the affected files. The local collector, plotter and table printer have edits beyond the reviewed remote branch. Preserve those edits and unrelated logs. Implement and test fixes in the order below. Use temporary directories and fake bucket operations for failure injection. No production deletion, live uploads, GPU jobs or retraining are needed.

## 1. Bind pruning to verified checkpoint contents (severity 3)

Read verify in scripts/remote_sync/hf_bucket_sync.py and prune in scripts/remote_sync/prune_verified.py. Verify already downloads each object and compares SHA-256. Its persistent output only records count and total size. Prune reconstructs those totals using the surviving files and an append-only deletion receipt. A replacement checkpoint with exactly the original length passes.

Persist an atomic manifest outside the tree being archived, after every remote comparison succeeds. Bind it to the bucket and run prefix and record each relative path, size and verified digest. Update prune callers to supply it. Legacy aggregate logs require fresh verification before deletion. Keep the existing path, completion and symlink protections. Validate the entire deletion set before removing anything. Coordinate pruning with any writers so a validated file cannot be replaced before unlink. Handle interruption between unlink and receipt persistence explicitly, with a durable record of intent or equivalent retry-safe mechanism.

Acceptance: a same-length replacement, wrong-prefix manifest, incomplete verification or legacy log permits zero deletions. A valid run removes only eligible checkpoint .pt files. An interrupted prune can finish against the same manifest and leaves an accurate receipt. Test on disposable files.

## 2. Make a failed archive recoverable on another node (severity 3)

In experiments/training/pace_ice/train_node_local_lora.slurm, the launcher rejects an existing result, trains and evaluates in a temporary directory, publishes records excluding all .pt files, then pushes and verifies from that directory. COMPLETE indicates evaluation completion. ARCHIVE_VERIFIED is written after verification. Once the allocation ends, local files may disappear.

Stage the selected checkpoint and every dependency needed to load it durably before exposing completion. Inspect the frozen selection and compact checkpoint references, including the frozen base. Preserve the archive contract: if verification certifies the whole run, retain or durably upload every promised object before relying on a later retry. Account for the shared quota that motivated node-local training. Document exactly which objects are staged and when staging can be released. Keep validated test records independently readable. Add an explicit archive-only retry that works from a different allocation and never enters training. Prevent concurrent or repeated retries from overwriting a verified result.

Acceptance: inject push and verify failures separately. Remove the simulated node-local directory, confirm evaluation records and selected weights remain usable, and complete the archive from durable state. Confirm no early ARCHIVE_VERIFIED, a second retry is safe, and successful verification precedes cleanup.

## 3. Reproduce plots from the checked-in snapshot (severity 2)

Use artifacts/training/pace_ice/results-summary-20261130/results.json as a frozen input. Remote code looks up the old seed-43 display label. The local plotter fixes that label but writes five PNGs before failing on the pending full-critic seed-42 650 x 512 replay. That exception also suppresses the independent OLMo figure.

Use stable replay identifiers in the collector and consumers, with explicit mappings for historical JSON labels. Preserve the meaning of both budgets. When an optional replay is pending, identify the unavailable comparison and render all independent figures. Malformed present data should still fail. Check scripts/figures/print_results_tables.py for the same coupling.

Acceptance: run scripts/figures/plot_results_summary.py SNAPSHOT EMPTY_OUTPUT_DIR and check all six November 30 figure filenames against the PNGs beside the snapshot. Exercise the completed 650 replay path using a fixture. Check older checked-in snapshots for compatibility with the inputs they contain. Leave historical JSON and report assets intact.

## 4. Collect a fresh run independently of historical diagnostics (severity 2)

Compare README.md steps 3–5 and scripts/README.md with scripts/figures/collect_results_summary.py, especially RUNS, REPLAYS, describe and main. The positional directory is treated as a parent of historical run names. Replay and SFT diagnostics are opened before the single final JSON write.

Add a documented manifest or explicit run-path interface that maps arbitrary completed run directories to their task and arm. Retain the existing historical collection command. Report missing optional diagnostics explicitly while preserving completed arm records and valid paired comparisons. Reject corrupt present data, inconsistent protocols and invalid explicitly required run paths. Update the README with a copyable invocation using its training output path. Exercise downstream rendering and table generation on partial collections wherever their required inputs exist.

Acceptance: using a temporary directory with an arbitrary run name and valid evaluation evidence, follow the documented entry point and confirm the expected score and identity in the JSON. Omit the 650 replay and check its pending status. Corrupt an input and confirm a clear failure. Check the historical invocation retains the completed results on a representative fixture.

## Completion and verification

Add focused regression tests for the failure cases above. Search the repository for callers of changed commands, including Slurm wrappers. Run focused tests, the available CPU suite, shell syntax checks for changed launchers and git diff --check. Record commands, outcomes and any environment limits. Stage only intended changes on tom/work. Inspect the staged diff before committing. No merge to main.

## Copyable goal

/goal On tom/work, resolve all four issues in prose/workflow/tasks/agent-tasks/20261201-210756_archive-and-reproduction-fixes.md. Treat its four acceptance sections and final verification section as completion criteria. Preserve existing local work and historical snapshots. Deliver digest-bound, retry-safe pruning; durable checkpoint recovery after a failed upload or verification on a different node without retraining; plotting of every supported figure from the November 30 snapshot with explicit pending diagnostics; and documented collection from arbitrary completed run paths with historical invocation compatibility. Demonstrate each failure and success path using temporary fixtures, run the specified checks, and commit the scoped fixes on tom/work. Use no production pruning, live uploads or GPU training. Report the commit, test outcomes and any genuinely unverified condition; do not claim completion with an unmet acceptance criterion.
