<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/horizontal-dark.svg">
    <img alt="FlashDreams" src="assets/logo/horizontal-light.svg" width="600">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
  <a href="https://nvidia.github.io/flashdreams/main/index.html"><img alt="Documentation" src="https://img.shields.io/badge/docs-latest-blue.svg"></a>
</p>

**FlashDreams** is a high-performance inference and serving library for
interactive autoregressive video and world models. It began as the optimized
runtime behind the [NVIDIA OmniDreams closed-loop demo for GTC 2026][omnidreams-blog]
and has grown into a general platform for real-time world-model applications
across gaming, autonomous vehicles, robotics, simulated or virtual
environments, and more.

> **This repository is a fork of [NVIDIA/flashdreams](https://github.com/NVIDIA/flashdreams).**
> It adds **WorldCache**: host-side K/V management for long causal rollouts.
> Everything below this note up to [Quickstart](#quickstart) describes the
> fork; the rest is the upstream README.

## WorldCache: K/V offload and a K/V bank on top of FlashDreams

A causal video model attends to the self-attention K/V of every past frame it
keeps. Upstream FlashDreams holds that K/V on the GPU for all layers, so the
attended history is capped by GPU memory: on a 96 GB card, LingBot-World v2
14B runs out of memory at a 40-frame window. WorldCache moves the K/V to
pinned host memory and brings it back one layer at a time, so GPU K/V memory
no longer grows with model depth and barely grows with history length.

Two pieces, both in `flashdreams/flashdreams/core/attention/`:

- **Layer-wise prefetch** (`LayerwiseKVOffload`, `kvcache.py`). Only two
  layers of K/V are on the GPU at any time. While layer `i` computes, a side
  CUDA stream copies layer `i + 1` from pinned host memory into the other
  slot; when layer `i` finishes, only the chunk it just wrote is copied back.
  The transfer overlaps with compute instead of waiting for it. The two slots
  are shared by the CFG cond and uncond branches.
- **K/V bank** (`KVBank`, `kvbank.py`). A pinned host store with a byte
  budget that keeps every chunk (or latent frame) generated past the sink,
  with per-entry metadata such as camera pose. It is the only host copy of
  that K/V: the rolling window is an index lookup over the newest entries, so
  rolling the window moves no memory. A pluggable `KVRetrievalPolicy` picks
  entries that have left the window and puts them back into attention, which
  then sees `[sink | retrieved | window]`. Shipped policies: recent, camera
  pose, landmark.

Models opt in through two config slots on `Wan21TransformerConfig`; there is
no model-specific code in `core`:

```python
derive_config(
    PIPELINE_LINGBOT_WORLD_V2_1P3B_CAUSAL_FAST_PERF,
    diffusion_model=dict(
        transformer=dict(
            window_size_t=40,
            sink_size_t=6,
            kv_offload=True,  # stream K/V through two GPU slots
            kv_bank=KVBankConfig(  # optional: retrieve 8 older frames by camera pose
                budget_gb=8, retrieve_size_t=8, policy=CameraPoseRetrieval()
            ),
        ),
    ),
)
```

`kv_bank` without `kv_offload` keeps the caches on the GPU and copies in only
the retrieved entries, once per chunk. Both options need
`use_cuda_graph=False`.

### Results

All numbers are from one RTX PRO 6000 Blackwell (96 GB, PCIe Gen5, pinned
host-to-device copy at 57.8 GB/s), LingBot-World camera-to-video, bf16,
steady-state seconds per autoregressive chunk.

**GPU memory.** "Resident" is upstream behavior: all K/V on the GPU.

| Model, attended history | Resident | Layer-wise offload | Slowdown |
| --- | --- | --- | --- |
| v2 1.3B, 46 frames | 33.5 GiB, 2.05 s | 22.4 GiB, 2.08 s | 1.5% |
| v2 1.3B, 166 frames | 64.6 GiB, 5.82 s | 24.5 GiB, 5.85 s | 0.5% |
| v1 Fast 14B, 18 frames (3 sink + 9 retrieved + 6 window) | 66.8 GiB, 4.44 s | 47.5 GiB, 4.50 s | 1.4% |
| v2 14B, 46 frames | out of memory (> 95 GiB) | 51.2 GiB, 9.58 s | n/a |

From 18 to 166 attended frames on 1.3B, resident memory grows from 26.3 to
64.6 GiB while offload grows from 21.9 to 24.5 GiB. The v2 14B run at 46
frames uses less GPU memory than the same model's resident 18-frame default
(69.3 GiB). The cost is host RAM: 93 GiB resident set size for that run.

**Speed against a naive offload.** The same offload with each design choice
turned off, as chunk time relative to the full design (K/V contents are
identical in every row):

| Variant | v2 1.3B, 46 frames | v1 Fast 14B, 18 frames | v2 14B, 46 frames |
| --- | --- | --- | --- |
| Full design | 2.08 s | 4.50 s | 9.59 s |
| Blocking write-back | 1.05x | 1.05x | 1.03x |
| No prefetch (fetch a layer only when it is needed) | 1.52x | 1.40x | 1.45x |
| Naive: pageable host memory, blocking copies | 1.91x | 1.72x | 1.78x |

So the full design is 1.7x to 1.9x faster than the naive offload and within
1.5% of keeping everything on the GPU. It works because a layer's fetch takes
0.5 to 0.7 of that layer's compute time, so the copy finishes before the
layer is needed: compute waits on K/V for about 2% of a forward, against 40%
without prefetch and 50% for the naive version.

Compared with [WorldKV](https://github.com/cvlab-kaist/WorldKV), which stores
to a CPU bank synchronously, the same 18-frame retrieval layout on v1 Fast 14B
runs at 4.50 s versus 7.84 s per chunk (1.74x) with 47.5 versus 78.5 GiB of
GPU memory. Part of that is not the bank: the two codebases' bank-free
sliding-window baselines already differ by 1.3x (4.44 s versus 5.83 s).

**Correctness.** Offload does not change the output. In eager mode the
decoded latents of offloaded and resident runs are bit-identical for every
chunk, with and without the bank (1.3B, 8 chunks).

### Limits

- With FP8 linears and attention, compute gets fast enough that the fetch no
  longer hides behind it. On 1.3B the fetch overtakes compute at about 46
  attended frames and offload is 4% to 14% slower than resident. On v1 Fast
  14B the offloaded bank costs 4.06 s per chunk against 3.16 s resident.
- Not compatible with CUDA graphs.
- Covers `BlockKVCache` in the Wan recipe only (LingBot-World today).
- The results above are about memory and speed. Whether retrieval improves
  long-range consistency over a sink plus sliding window is still being
  evaluated; see [`WORLDCACHE.md`](WORLDCACHE.md).

### Try it

```bash
uv sync --package flashdreams-lingbot --inexact --extra dev
uv run pytest -m ci_cpu flashdreams/tests/test_kvcache.py  # offload vs resident parity, bank
bash experiments/kv_offload/compare.slurm                  # baseline / resident / offload / bank on one GPU
```

The comparison script needs its output and cache paths set first; see
[`WORLDCACHE_EXPERIMENTS.md`](WORLDCACHE_EXPERIMENTS.md).

`cam2v-lingbot-world-v2-1p3b-causal-fast-perf-fullkv-offload` is a ready-made
app that keeps a full 20-chunk history on the host. Set
`FLASHDREAMS_KV_OFFLOAD_TIMING=1` to log per-layer fetch, compute, and stall
times. Design notes and the full experiment log are in
[`WORLDCACHE.md`](WORLDCACHE.md); the file-by-file map is in
[`WORLDCACHE_IMPL.md`](WORLDCACHE_IMPL.md).


## Quickstart

The complete setup is in our
[quick-start guide](https://nvidia.github.io/flashdreams/main/quickstart/index.html#install).

## Checkout Our Demos! 🎉

Quick-start to our interactive driving demo is [here](https://nvidia.github.io/flashdreams/main/quickstart/index.html#run-your-first-model).

![](docs/source/_static/demo_clips/interactive-drive.avif)

Checkout our game-like crazy-robotaxi demo [here](https://nvidia.github.io/flashdreams/main/demos/crazy_robotaxi/).

![](docs/source/_static/demo_clips/crazy-robotaxi.avif)

Try [Cosmos3 Nano Sim Auto](integrations_v2/cosmos3_nano_sim_auto/README.md)
for multiview driving with prepared HD maps and optional LiDAR.

## Developer guides

### For Demo Developers

Make demos using world-models with our [Demo API](https://nvidia.github.io/flashdreams/main/documentation/demo_api/).

### For Model Developers

Implement world-models with our [Inferencing API](https://nvidia.github.io/flashdreams/main/documentation/inferencing_api/).

## Contributing

For how to contribute, see [`CONTRIBUTING.md`](CONTRIBUTING.md).
New integrations, bug reports, feature requests, performance tuning, and
documentation edits are all welcome.

Use [GitHub Issues](https://github.com/NVIDIA/flashdreams/issues) to report defects or request improvements.

Join us on the [NVIDIA Omniverse Discord](https://discord.com/invite/nvidiaomniverse)
to share your results and take part in technical discussion! Channel: [`#flashdreams`](https://discord.gg/cMt2mHm4aN)

## Security

To report a potential security vulnerability, follow the coordinated
disclosure process in [`SECURITY.md`](SECURITY.md).

## License

FlashDreams is released under the [Apache License 2.0](LICENSE). Third-party
components and their licenses are listed in
[`THIRD-PARTY-NOTICES`](THIRD-PARTY-NOTICES) and [`NOTICE`](NOTICE). The
repository is REUSE-compliant; see [`REUSE.toml`](REUSE.toml) and
[`LICENSES/`](LICENSES/). The independently packaged
[Ludus renderer](integrations_v2/omnidreams/impl/ludus-renderer/LICENSE) retains its own Apache license file;
[upstream cudaraster terms](integrations_v2/omnidreams/impl/ludus-renderer/ludus_renderer/_cpp/cudaraster/LICENSE)
and per-file exceptions are described in the third-party notices.

## External materials

**NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.**

## Citation

If FlashDreams is useful in your research or product, please cite the project:

```bibtex
@misc{flashdreams2026,
  title        = {FlashDreams: High-performance inference and serving for
                  interactive autoregressive video and world models},
  author       = {{FlashDreams Contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/NVIDIA/flashdreams}},
}

@misc{nvidia2026omnidreams,
  title         = {{NVIDIA} {OmniDreams}: Real-Time Generative World Model for Closed-Loop Autonomous Vehicle Simulation},
  author        = {Basant, Aarti and Kar, Amlan and Paschalidou, Despoina and Wei, Fangyin and Ferroni, Francesco and Garcia Cobo, Guillermo and Turki, Haithem and Ling, Huan and Seo, Jaewoo and Lucas, James and Wu, Jay Zhangjie and Wang, Jialiang and Lorraine, Jonathan and Gao, Jun and He, Kai and Tothova, Katarina and Xie, Kevin and Tyszkiewicz, Micha{\l} and Wu, Qi and de Lutio, Riccardo and Li, Ruilong and Fidler, Sanja and Kim, Seung Wook and Shen, Tianchang and Cao, Tianshi and Pfaff, Tobias and Lew, William and Wu, Xindi and Ren, Xuanchi and Lu, Yifan and Zhang, Yuxuan and Gojcic, Zan and Wang, Zian},
  year          = {2026},
  eprint        = {2606.03159},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2606.03159},
  url           = {https://arxiv.org/abs/2606.03159},
}
```

[omnidreams-blog]: https://research.nvidia.com/labs/sil/projects/omnidreams-blog/
