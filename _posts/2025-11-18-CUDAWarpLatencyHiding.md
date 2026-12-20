---
title: CUDA(4) — Warp Latency Hiding
by: hdimmfh
date: 2025-11-18 01:40:00 +0900
categories: [GPU, CUDA]
tags: [Warp, SM Partition, CUDA, Nsight]
---

🔍 **Understanding Warp Scheduling and Latency Hiding**

> “Many warps, four partitions — and only one warp per partition can run each cycle.”  
> This post breaks down how SM partitions actually execute warps, how latency hiding really works, and why warp eligibility matters more than warp count.

---

## ① Overview

Modern NVIDIA GPUs rely on **massive concurrency** rather than making a single warp fast.  
On A100:

- 4 SM partitions
- Up to one eligible warp selected per partition per cycle
- Up to 64 resident warps per SM

Having more resident warps can increase the chance that a scheduler finds an eligible warp when others stall.

---

## ② SM Partition Architecture (A100)

A single SM is divided into 4 independent partitions, each containing:

- Warp Scheduler  
- Dispatch Unit  
- Register File slice  
- L0 instruction cache  
- Execution pipelines (FP32 / INT / LDST / Tensor)

Each partition can select an eligible warp to issue in a cycle:

```
Partition 0 → warp A
Partition 1 → warp B
Partition 2 → warp C
Partition 3 → warp D
```

<div style="text-align:center;">
  <img src="https://github.com/hdimmfh/hdimmfh.github.io/blob/main/_data/blog-img-repo/img/gpu/component/warp-scheduler.gif?raw=true" width="350">
  <br>
  <em>Figure 1. Warp-Scheduler: Selected Warp.</em>
</div>

---

## ③ Warp States — Active, Eligible, Stalled, Selected

- Active :
    - Active = Eligible + Stalled
    - Warp is resident on the SM.
- Eligible — warp is ready to issue
- Stalled — warp is waiting (memory, dependency, pipeline)
- Selected — warp chosen by the scheduler this cycle

> ⚠️ Note: \
> The scheduler selects an eligible warp to issue. A stalled warp stays resident until it can issue again.
---

## ④ Cache Line Hit vs Cache Line Divergence

1. **Coalesced access**  
   When 32 threads read consecutive 4-byte words beginning at a 32-byte-aligned address, the warp requests four 32-byte sectors.
2. **Scattered access**  
   When those addresses span more sectors, the warp requests more sectors. Cache hits can avoid fetching data from lower levels, while the address pattern determines how many sectors the warp touches.

See the [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#coalesced-access-to-global-memory) for examples.

---

## ⑤ Shared Memory: Why Bank Distribution Matters

![Bank Conflict](https://github.com/hdimmfh/hdimmfh.github.io/blob/main/_data/blog-img-repo/img/gpu/architecture/nvidia-sm-cache-memory-conflict.png?raw=true)
*Figure 2. Bank Conflict in Shared Memory per SM.*

1. Shared Memory (SMEM) is:
    - on-chip  
    - multi-banked  
    - extremely low latency  

2. When 32 threads hit `32 different banks`:
    - all banks operate in **parallel**  
    - no bank conflict for that warp request  

A shared-memory bank conflict occurs when lanes in one warp request different addresses in the same bank. A read of the same word by multiple lanes can be broadcast.

---

## ⑥ How Latency Hiding Works

A scheduler hides latency by issuing instructions from an eligible warp while other resident warps wait.

When a warp stalls:
```
if (eligible warp exists):
    scheduler issues it → latency hidden
else:
    no eligible warp → wasted cycle
```

For all four schedulers to select a warp in the same cycle, each needs an eligible warp in its own pool. Issuing from every scheduler can help sustain throughput, which also depends on the instruction mix and execution pipelines.

---

## ⑦ Timeline Example

1. Cycle 10  
    - Warp 3 selected  
    - Warp 7 **eligible**
    - Warp 12 stalled  
2. Cycle 11  
    - Warp 3 stalls  
    - Warp 7 **becomes selected**

> ⚠️ Note: \
> If no warp is eligible → partition idle → SM underutilized.

---

## ⑧ Summary Table

| Concept | Meaning |
|--------|---------|
| Active Warp | Lives on SM |
| Eligible Warp | Ready to issue |
| Stalled Warp | Waiting |
| Selected Warp | Issued this cycle |
| Partition Rule | 1 warp per cycle |
| A100 Schedulers | Up to four warp selections per SM per cycle |
| Latency Hiding | Needs eligible warps |

---

## ⑨ TL;DR

- A100 SM = 4 independent partitions  
- Each partition can select **one eligible warp per cycle**. Multiple warps can remain resident and have work in flight.  
- Occupancy increases the chance of eligible warps  
- Latency hiding = issuing from eligible warps while others wait  
- No eligible warp → cycle wasted

Maintaining enough **eligible warps** is the real key to GPU performance.

---

## ⑩ AMD GPU Perspective — Wavefront-Level Latency Hiding

AMD GPUs follow a similar philosophy of massive concurrency, but the execution and latency hiding model differs at a fundamental level.

- Execution unit: `Wavefront` (64 threads)
- SIMD width: `64 lanes`
- A single SIMD can hold `multiple resident wavefronts`
- Issue is `interleaved`, not fully parallel

On AMD architectures (GCN / RDNA), a SIMD typically **issues one wavefront instruction per cycle**, while multiple wavefronts remain resident to tolerate stalls.

![AMD SIMD Latency Hiding](https://github.com/hdimmfh/hdimmfh.github.io/blob/main/_data/blog-img-repo/img/gpu/architecture/amd-cu-simd-operations.png?raw=true)
*Figure 3. AMD SIMD Latency Hiding.*

- AMD does **not rely on fine-grained pipeline-level latency hiding inside a single wavefront**
- Instead, latency is hidden by **switching between different wavefronts**
- If no ready wavefront exists, the SIMD **idles for the cycle**

---

## ⑪ AMD vs NVIDIA (At a Glance)

| Aspect | AMD | NVIDIA |
|------|-----|--------|
| Execution unit | Wavefront (64) | Warp (32) |
| Issue model | Interleaved | Partition-parallel |
| Max issue per cycle | 1 WF per SIMD | 1 warp per partition |
| Latency hiding | Wavefront switching | Warp scheduling + partitions |
| Sensitivity | Occupancy, registers | Warp eligibility |

---

> **Takeaway**:  
> AMD GPUs hide latency by maintaining enough *independent wavefronts* to switch between,  
> while NVIDIA GPUs hide latency by issuing multiple warps in parallel across SM partitions.
