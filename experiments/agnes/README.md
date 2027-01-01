# Agnes 3.1 Flash · 混合立方体 NVLink

This experiment targets [7900d6ce8ab3f2c9fe2a9b1a92d077cc06924e81](https://github.com/tuxKOH/firefly/tree/7900d6ce8ab3f2c9fe2a9b1a92d077cc06924e81) in a separate worktree. It changes the model contract. Keep the normal Qwen4 build and its caches separate. Follow the license and build requirements of that checkout. Use Linux, SM70, CUDA 12.9 and GCC 13. The weights remain subject to their original terms.

The [converter and measurement tables](https://github.com/yayamiao-lab/V100-Inference-Lab/tree/main/agnes) describe the BF16 snapshot and the mixed NVFP4 layout. The 48 logical layers retain separate state. When sharing is enabled, the loader checks the repeated routed experts before reusing storage. Savings are about 1,728 MiB/rank for TP2 and 864 MiB/rank for TP4. Keep the original layers on disk.

Run the following from the root of the experiment branch. A full clone is recommended. Fetch the measured commit first if needed.

```bash
patchfile="$PWD/experiments/agnes/agnes.patch"
git fetch --no-tags https://github.com/tuxKOH/firefly.git 7900d6ce8ab3f2c9fe2a9b1a92d077cc06924e81
git worktree add --detach "../agnes-fly" 7900d6ce8ab3f2c9fe2a9b1a92d077cc06924e81
cd "../agnes-fly"
git apply --check "$patchfile"
git apply "$patchfile"
```

Build ninfer-serve for SM70 as in the pinned tree. This worktree repurposes the Qwen4 target for Agnes. Never pass a Qwen4 package to this binary. Convert the mixed NVFP4 directory NV into a new artifact.

```bash
python3 -m tools.convert.qwen4_35b_a3b.convert --model "$NV" --plan
python3 -m tools.convert.qwen4_35b_a3b.convert --model "$NV" --out "$PACK"
NINFER_AGNES_SHARE_EXPERTS=1 AGNES_TP2_BATCHED=1 ninfer-serve "$PACK" --tp 2 --devices 0,1 --model-id agnes --host 127.0.0.1 --port 8080 --kv-capacity 1048576 --kv-dtype int8 --no-prefix-reuse --preserve-thinking --spec mtp --draft-tokens 3 --volta-fast-decode --max-context 1048576 --max-concurrency 1 --prefill-chunk 2048 --default-max-tokens 131072 --max-output-tokens 131072
```

For TP4 use --tp 4 --devices 0,1,2,3 and omit AGNES_TP2_BATCHED. With a 700 MHz cap and 32K capacity, 12 fixed short requests measured 73.50 tok/s on TP2 and 133.64 on TP4. The 1M selector extension has sampled checks. The exhaustive 32K index audit applies only to the earlier 32K experiment.

Send text requests with reasoning_effort set to xhigh and thinking_budget set to 65536. The output limit includes thinking. To reserve all 131072 generated tokens, the rendered input must fit in 917504 tokens. Very long generations can repeat. The short-request rates above used thinking off and greedy decoding. The commands are portable examples from the measured setup. The original deployment used isolated builds and staged relinking. This consolidated patch has been checked against the pinned source. A fresh end-to-end rebuild of these examples has not been timed.
