# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @MrRoy09 (solo)
- Branch of the public fork that holds the final code: work

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

The single-GPU LoRA SFT step of Inkling-2-Mini runs faster on a B200 and trains the same rows to the same losses. Fused Triton kernels in `halo/kernels` replace the decoder's eager norms, clips, gates, short convolutions and expert activation. The relative attention runs on FlashAttention-4's SM100 kernels, which take the learned relative bias and return its gradient through score hooks. Where no layer is checkpointed, the decoder's forward and backward replay from one CUDA graph. A plan priced from one probed step checkpoints only the layers the device cannot hold. The LM head, the LoRA linears and the expert GEMMs run on tensor-core kernels sized to their operands.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

3,268.5 tokens/s/GPU on the base and 17,238.1 with the change, 5.27x: the geometric mean over the 9 points of the reference row `inkling2-mini-sft-lora-1gpu` that both sides fit. One B200, `thinkingmachines/Inkling-2-Mini`, 25 steps, seed 42, 3 interleaved repeats a side against base `70cd62be`. Every kit check passed on every repeat.

| Point | Base tokens/s/GPU | With the change | Speedup |
|---|---|---|---|
| seq 1k, batch 1 | 1,389.5 | 9,850.0 | 7.09x |
| seq 1k, batch 16 | 3,653.4 | 21,951.4 | 6.01x |
| seq 2k, batch 1 | 2,775.6 | 14,129.8 | 5.09x |
| seq 2k, batch 12 | 3,828.5 | 19,771.5 | 5.16x |
| seq 4k, batch 1 | 3,783.1 | 16,956.3 | 4.48x |
| seq 4k, batch 7 | 3,934.0 | 18,825.0 | 4.79x |
| seq 8k, batch 1 | 3,839.9 | 18,899.2 | 4.92x |
| seq 8k, batch 3 | 3,886.5 | 18,927.1 | 4.87x |
| seq 16k, batch 1, also its largest batch | 3,553.2 | 19,487.2 | 5.48x |
| seq 32k, batch 1 | does not fit | 16,569.8 | not counted |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

One B200, about 2 minutes.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [Liger-Kernel](https://github.com/linkedin/Liger-Kernel)
- [FlashAttention-4 and its CuTe DSL kernels](https://github.com/Dao-AILab/flash-attention)
- [QuACK grouped GEMM](https://github.com/Dao-AILab/quack)
- [Triton](https://github.com/triton-lang/triton)
- [PyTorch CUDA graphs](https://github.com/pytorch/pytorch), `torch.cuda.make_graphed_callables`

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

- The result is from one B200. FA4 and the QuACK expert GEMM need compute capability 10.x; another GPU takes the Triton attention and torch's grouped GEMM.
- Previews only, one repeat a side on an earlier commit, no claim: 4.61x over four of the row's points on an H200 and 3.73x over four on an H100, with the kit's one-repeat checks passing.
- The CUDA graph covers steps with no checkpointed layer. At the largest batches the plan checkpoints some layers and those steps run eager.
- The gains apply to LoRA on the attention layers with frozen experts and router.
- Not bit-identical to the base, inside the kit's loss checks: the fused kernels, the relative attention, the LM head and loss, and the LoRA linears. The manifest's `notes` say how each differs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @MrRoy09, 2026-12-02
