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

The single-GPU LoRA SFT step of Inkling-2-Mini runs faster on a B200 and trains the same rows to the same losses. Fused Triton kernels in `halo/kernels` replace the decoder's eager norms, clips, gates, short convolutions and expert activation. The relative attention runs on FlashAttention-4's SM100 kernels, which take the learned relative bias and return its gradient through score hooks. Where no layer is checkpointed, the decoder's forward and backward replay from one CUDA graph. A plan priced from one probed step checkpoints only the layers the device cannot hold. The LM head, the LoRA linears, the expert GEMMs and the router run on tensor-core kernels sized to their operands.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

One B200.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [Liger-Kernel](https://github.com/linkedin/Liger-Kernel)
- [FlashAttention-4 and its CuTe DSL kernels](https://github.com/Dao-AILab/flash-attention)
- [QuACK grouped GEMM](https://github.com/Dao-AILab/quack)
- [Triton](https://github.com/triton-lang/triton)
- [PyTorch CUDA graphs](https://github.com/pytorch/pytorch), `torch.cuda.make_graphed_callables`

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

- Measured on one B200 only. FA4 and the QuACK expert GEMM need compute capability 10.x; another GPU takes the Triton attention and torch's grouped GEMM, which were not measured.
- No other reference row was measured.
- The CUDA graph covers steps with no checkpointed layer. At the largest batches the plan checkpoints some layers and those steps run eager.
- The gains apply to LoRA on the attention layers with frozen experts and router.
- Not bit-identical to the base, inside the kit's loss checks: the router logits, the fused kernels, the relative attention, the LM head and loss, and the LoRA linears. The manifest's `notes` say how each differs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @MrRoy09, 2026-12-02
