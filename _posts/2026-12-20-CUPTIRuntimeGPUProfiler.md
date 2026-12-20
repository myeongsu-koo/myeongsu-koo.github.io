---
title: CUPTI(1) — Runtime GPU Profiling
by: hdimmfh
date: 2026-12-20 07:52:43 +0900
categories: [GPU, CUDA]
tags: [GPU Profiling, CUDA, CUPTI, PM Sampling]
mermaid: true
---

🔍 **What Does 100% GPU Utilization Tell Us About Performance?**

> CUPTI makes it possible to build a runtime GPU profiler that samples hardware counters while an AI workload runs. A collector can turn those samples into a time series and show when compute, cache, or memory behavior changes alongside application throughput.

---

## ① Motivation — Why Build a Runtime GPU Profiler?

NVML, `nvidia-smi`, and DCGM help answer whether a GPU is busy, how much memory it uses, and whether power or temperature has changed. For the usual GPU utilization field in `nvidia-smi`, 100% means that at least one kernel was executing throughout the sampling period. It leaves open how many Streaming Multiprocessors (SMs) were active, how heavily the Tensor Cores were used, and whether kernels were waiting on memory.

```mermaid
flowchart TD
    A["100% GPU utilization"]
    A --> B["High compute throughput"]
    A --> C["Warps waiting on memory"]
```

Both workloads can keep the device busy. The second workload could take longer to process the same number of tokens. To understand why, we need measurements from the hardware resources doing the work and an application metric such as tokens per second, step time, or request latency. [NVIDIA System Management Interface](https://docs.nvidia.com/deploy/nvidia-smi/)

---

## ② Is Runtime GPU Profiling Possible?

**Yes.** A runtime profiler can collect selected hardware measurements while a CUDA workload continues executing. NVIDIA introduced the CUPTI PM Sampling API in CUDA 12.6 for Turing and later GPUs. It samples GPU performance monitors at a configured interval while the workload runs. A compatible set of metrics can be collected in a single pass without replaying kernels. Metric availability, compatible counter combinations, and supported sampling triggers depend on the GPU and software version. [CUPTI Release Notes](https://docs.nvidia.com/cupti/12.9/release-notes/release-notes.html#updates-in-cuda-12-6), [CUPTI PM Sampling](https://docs.nvidia.com/cupti/main/main.html#cupti-pm-sampling-api)

```mermaid
flowchart TD
    A["GPU hardware counters"]
    A --> B["CUPTI samples"]
    B --> C["Runtime metrics"]
```

The collector can drain the GPU sampling buffer on a separate thread, evaluate completed samples, and publish timestamped metrics to an exporter. Sampling and dashboard updates can run at different intervals, so the collector can capture short workload phases and export coarser summaries with sample-loss information.

---

## ③ GPU Monitoring vs. GPU Performance Profiling

| Question | Monitoring with NVML, nvidia-smi, or DCGM | Profiling with CUPTI |
|---|---|---|
| Is the device busy, hot, or close to its power limit? | Device telemetry | Use device telemetry alongside profiling |
| How active are SMs, Tensor Cores, and device memory? | Selected hardware metrics through DCGM Profiling | PM Sampling for compatible metrics |
| How do cache and memory metrics change during execution? | Depends on the metrics exposed by the tool | PM Sampling with supported metric sets |
| When did CUDA calls, kernels, and copies occur? | Device-level time series | Activity records and Callback API notifications |
| Where do warps stall? | Device-level activity trends | PC Sampling for sampled instruction locations and stall reasons |
| What happened inside a selected kernel or region? | Workload-level trends | Range Profiling for hardware metrics within selected ranges |

DCGM already collects hardware-counter metrics, including SM and Tensor Core activity. A CUPTI-based collector gives us control over which compatible metrics we sample, how often we sample them, and how we process the results. [NVIDIA DCGM Profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html), [CUPTI Overview](https://docs.nvidia.com/cupti/overview/overview.html)

---

## ④ What a Runtime GPU Profiler Can Show

A runtime profiler makes hardware behavior visible across workload phases. For example, label the prefill and decode phases of an LLM serving run, then compare supported SM, Tensor Core, cache, or DRAM metrics with request latency and tokens per second. The resulting timeline shows where to investigate even if device utilization stays high throughout the run.

| What changes during execution? | What the profiler can help investigate |
|---|---|
| DRAM throughput rises while tokens per second fall | Whether device-memory bandwidth is limiting that phase |
| SM activity stays high while Tensor Core activity falls | Whether the phase is spending more time on other instruction pipelines or waiting on dependencies |
| A latency spike coincides with changes in GPU activity | Whether a CUDA trace around that interval can explain the spike |

These patterns guide the next measurement. When several workloads share a GPU, the profiler should report the verified device or instance scope. Attributing the sample to a particular process or kernel requires additional correlation.

---

## ⑤ Understanding the CUDA Software Stack

On Linux, the CUDA Runtime, CUDA Driver API, and NVIDIA kernel-mode driver occupy different layers.

| Layer | Role | Examples |
|---|---|---|
| CUDA Runtime | Provides application-facing operations and manages details such as primary-context initialization | `libcudart`, `cudaMalloc`, `cudaMemcpyAsync` |
| CUDA Driver API | Exposes lower-level control over CUDA contexts, modules, and work submission from user space | `libcuda.so.1`, `cuModuleLoad`, `cuLaunchKernel` |
| NVIDIA kernel-mode driver | Manages GPU resources and mediates access to the hardware from the operating system | Device access, GPU memory management, and execution support |
| CUPTI | Provides profiling and tracing interfaces that use driver and GPU capabilities | `libcupti.so`, Activity API, PM Sampling API |

A framework can submit work through the CUDA Runtime or call the Driver API directly. CUPTI runs alongside that execution path. Activity records can describe CUDA work as it happens, while PM Sampling measures what selected parts of the GPU are doing over time. [CUDA Driver API in the CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html), [CUPTI Usage Guide](https://docs.nvidia.com/cupti/main/main.html)

---

## ⑥ How CUPTI Turns Samples into Metrics

### Configure the counters

A metric may depend on several raw counters. For example, a bandwidth metric needs a byte count and an elapsed time. The profiler queries available metrics and builds a **configuration image** that describes how to schedule the required counters. PM Sampling requires a configuration that fits in one pass. Two metrics can each be supported on a GPU and still require separate sessions when requested together.

### Collect and decode

The collector enables sampling for a CUDA device and supplies the configuration, trigger interval, and hardware buffer size. After `cuptiPmSamplingStart()`, raw samples accumulate in the hardware buffer while the workload runs. A collection thread can periodically call `cuptiPmSamplingDecodeData()` to drain that buffer into a **counter data image** in host memory. The decoder reports conditions such as hardware buffer overflow or a full counter data image.

### Evaluate and export

For each completed sample, the collector reads its start and end timestamps and calls `cuptiProfilerHostEvaluateToGpuValues()` to obtain metric values. Keeping the sample interval, metric units, and device identity with each result makes it easier to correlate with application telemetry. When aggregating bandwidth over unequal intervals, use total bytes divided by total observed time, or the equivalent duration-weighted rate. [CUPTI Usage Guide — Configuration and Evaluation](https://docs.nvidia.com/cupti/main/main.html#configuration), [CUPTI PM Sampling API](https://docs.nvidia.com/cupti/api/group__CUPTI__PM__SAMPLING__API.html)

---

## ⑦ What a Runtime Collector Needs to Validate

| Question | What to check |
|---|---|
| Which work is represented? | Start with one workload on one GPU. Add a second process and check whether its activity affects the samples. Label results with the verified measurement scope. |
| Can we attribute samples to a process? | Correlate samples with separate context or execution traces where supported. A sample spanning work from several contexts can still contain contributions from more than one process. |
| Can sampling keep up? | Measure lost samples, decode time, and workload throughput at several intervals. Include latency percentiles when profiling a serving workload. |
| Can the collector run on the target setup? | Verify metric support, driver permissions, and GPU identity on each target. Test multi-GPU and MIG configurations separately. |
| Can it coexist with other tools? | Check for contention with DCGM profiling or Nsight sessions using the same performance-monitoring resources. Represent unavailable data as a gap in the time series. |

A practical first test is to run a compute-heavy workload and a bandwidth-heavy workload on the same GPU. Run each with sampling disabled and enabled. Compare throughput, latency, the counter time series, and sample loss to measure both what the profiler reveals and what collection costs. [Nsight Compute Profiling Guide — PM Sampling](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#pm-sampling), [CUPTI Result Codes](https://docs.nvidia.com/cupti/api/group__CUPTI__RESULT__API.html)

---

## Key Takeaway

A runtime profiler built on CUPTI can collect timestamped hardware measurements during execution using a compatible single-pass metric set. Correlate those measurements with workload phases and throughput to see **when** performance changes, then use a targeted trace or kernel profile to investigate the cause.

---

## TL;DR

- GPU utilization measures how long the GPU was busy. Hardware metrics add information about the resources used during that time.
- CUPTI PM Sampling collects timestamped measurements while a workload runs, using a configuration that fits in a single pass.
- A runtime collector can decode and evaluate samples as they arrive, then export them with device identity, measurement scope, and sample-loss information.

---

## References

- [CUPTI Release Notes — CUDA 12.6](https://docs.nvidia.com/cupti/12.9/release-notes/release-notes.html#updates-in-cuda-12-6)
- [CUPTI Usage Guide — PM Sampling](https://docs.nvidia.com/cupti/main/main.html#cupti-pm-sampling-api)
- [NVIDIA DCGM Profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)
- [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

> 🔗 Related post [How to Analyze GPU Runtime Performance]({% post_url 2026-09-24-GPUProfilingSteps %})
