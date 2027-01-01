---
title: CUPTI(2) — DCGM Alone Cannot Tell You Whether Your GPU Is Efficient
by: hdimmfh
date: 2027-01-01 00:00:00 +0900
categories: [GPU, CUDA]
tags: [GPU Profiling, CUDA, CUPTI, DCGM, PM Sampling]
---

🔍 **Your GPU is at 100% utilization. Is it doing useful work efficiently?**

> Without measurements from the GPU's execution and memory pipelines, a utilization number cannot answer that question. DCGM is valuable operational telemetry. CUPTI lets us investigate the hardware behavior behind it.

---

## ① Busy Is Not Fast

The familiar GPU utilization number is a time-based signal: it reports the fraction of a sampling period during which one or more kernels were executing. A kernel can keep that number high while making little progress because it is waiting on data, issuing instructions slowly, or using only a small part of the machine. It says nothing by itself about tokens per second, training steps per second, or request latency. [NVIDIA NVML API Reference](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceStructs.html)

This is the question I wanted to answer while building a runtime GPU bottleneck detector: **when a GPU is busy, what is it actually doing?** A device-level utilization graph did not give enough information to distinguish computation from memory traffic or a lack of ready work.

## ② What DCGM Can Tell Us

DCGM is useful for continuous fleet monitoring. It exposes health and operating signals such as clocks, power, temperature, and memory use. Its profiling module also exposes real hardware performance fields, including SM activity, Tensor Core activity, and device-memory activity. So the literal claim “DCGM has no performance metrics” would be wrong. [NVIDIA DCGM Profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)

The limit is in the **question a dashboard value can answer**. A high SM-activity field says SMs were active during the interval; it does not prove that the instruction pipeline reached high throughput. Memory activity does not, on its own, identify which phase or kernel generated the traffic. DCGM's interval averages help locate a device or time window to investigate, but a single field is not an efficiency verdict.

## ③ The Difference CUPTI Made

CUPTI's PM Sampling API can collect selected performance-counter metrics during execution and attach GPU timestamps to the samples. I used it to observe SM instruction throughput and DRAM read throughput across controlled workload phases. These are different dimensions of work, both expressed relative to the metric's peak sustained rate. A compatible metric set must fit in one collection pass on the target GPU. [NVIDIA CUPTI PM Sampling Guide](https://docs.nvidia.com/cupti/main/main.html#cupti-pm-sampling-api)

In three repeated captures on a T4, the median values within each workload phase looked like this:

| Controlled workload | SM instruction throughput | DRAM read throughput |
|---|---:|---:|
| Arithmetic-heavy | About 48% | About 0% |
| DRAM-read-heavy | About 10% | About 64% |
| Idle | About 0% | About 0% |

The table uses medians of interior samples, excluding phase boundaries. The first two workloads were both active, but they stressed different hardware resources. That distinction is the point: “GPU busy” cannot tell us whether the active phase is issuing instructions or moving data from DRAM. These measurements came from purpose-built workloads, not an application benchmark or a DCGM-versus-CUPTI accuracy test. They do not establish universal bottleneck thresholds.

## ④ A Counter Is a Clue, Not a Diagnosis

Even the CUPTI values above need context. High DRAM throughput with low instruction throughput suggests investigating memory pressure; it does not prove every kernel is memory-bound. Low instruction throughput can also arise from too little parallel work, dependencies, or a workload that spends time in another pipeline. A low count of *eligible warps* can show that few warps are ready to issue, but it does not identify the reason they are waiting.

For a useful diagnosis, I would line up four kinds of evidence:

1. **Application outcome:** latency, throughput, or completed work per second.
2. **Device state:** utilization, power, clocks, and health from DCGM.
3. **Hardware behavior:** timestamped instruction, memory, and scheduler signals collected with CUPTI where supported.
4. **Execution context:** workload phase markers and, when needed, a CUDA timeline or a targeted kernel profile.

Compare these over the same representative interval. If application throughput falls while the GPU remains busy, the counters can tell us which resource changed. A trace or kernel profile can then narrow down the cause. CUPTI sampling is generally device-scoped; attributing a sample to one process or kernel requires additional correlation when workloads share the GPU.

## ⑤ The Practical Rule

Use DCGM to notice that something changed and to check the GPU's operating conditions. Use CUPTI when the question becomes **how the GPU's execution resources were used during that change**. Check metric availability, collection-pass compatibility, sample loss, and measurement overhead on the actual GPU before trusting a live dashboard.

The strongest performance claim still comes from application output: did the same workload finish faster or process more work? Hardware counters explain *why* that result may have changed. Without them, 100% GPU utilization is only a statement that the device was occupied.

---

## TL;DR

- GPU utilization measures busy time, not useful throughput.
- DCGM includes genuine profiling fields, but one dashboard metric cannot diagnose efficiency.
- CUPTI exposes timestamped hardware counters that help distinguish execution and memory behavior; correlate them with application results.

---

## References

- [NVIDIA DCGM Profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)
- [NVIDIA CUPTI PM Sampling Guide](https://docs.nvidia.com/cupti/main/main.html#cupti-pm-sampling-api)
- [NVIDIA NVML API Reference](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceStructs.html)

> 🔗 Related post: [CUPTI(1) — Runtime GPU Profiling]({% post_url 2026-12-20-CUPTIRuntimeGPUProfiler %})
