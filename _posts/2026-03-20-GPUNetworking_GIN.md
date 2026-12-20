---
title: GPU I/O(2) — GIN
by: hdimmfh
date: 2026-03-21 16:00:00 +0900
categories: [GPU, GPU Network]
tags: [GPUDirect, RDMA, GIN, NCCL]
---

🔍 **Understanding GPU-Initiated Networking (GIN)**

> While GPUDirect RDMA enables direct transfers to and from GPU memory, GIN lets GPU kernels initiate network operations.

---

## ① GPU Data Movement Architecture

In this host-driven example, the CPU submits the transfer after the GPU produces the data:

```
[GPU Kernel Execution & Remote Transfer Flow]

① Sender Node (Host CPU & GPU)
1-1. Wait for GPU: Poll CUDA Event (Check if Kernel is complete)
1-2. Work Submission: Create WQE (Work Queue Element) with Remote Address
1-3. Doorbell Ring: Notify NIC (Trigger RDMA Send/Write)

② Network Layer (NIC / RDMA)
2-1. Direct Access: NIC reads data directly from GPU Memory (GPUDirect RDMA)
2-2. Data Transport: Execute RDMA Operation (Zero-copy transfer)

③ Receiver Node (Host CPU & GPU)
3-1. Check Completion: Poll CQ (Completion Queue) for incoming data
3-2. Kernel Launch: Signal/Trigger GPU Kernel (Start processing received data)
```

When a workload repeatedly waits for the host to submit small transfers, those handoffs can create gaps in GPU execution.

<div style="background-color: white; padding: 2px; margin-top: 10px; border-radius: 8px; text-align: center; border: 1px solid #eee;">
  <img src="https://github.com/hdimmfh/hdimmfh.github.io/blob/main/_data/blog-img-repo/img/gpu/network/cpu-centeric-gpu-networking.png?raw=true" 
    alt="CPU-Centric GPU Networking">
  <p style="margin-top: 15px; margin-bottom: 0px; padding: 0px; font-style: italic; color: #666;">Figure 1. CPU-centric Networking.</p>
</div>
 
- Unblock GPU Processing(3): Once the data transfer is complete, the CPU verifies the arrival and signals the waiting GPU to begin processing. This step, highlighted in red, represents the CPU-centric Control Plane where host intervention is required to trigger the next task.

> 🔗 For a deeper dive into the history and types of GPU data transfers, refer to:
> - [NVIDIA Documentation: GPUDirect RDMA ](https://docs.nvidia.com/cuda/gpudirect-rdma/) 
> - [HDIMMFH Blog: GPU Data Movement History]({% post_url 2025-12-15-GPUIO_RDMA_GDS %})

---

## ② GPU-Initiated Networking (GIN)

If GPUDirect RDMA built the "Highway" for data, `GIN` finally hands the "Steering Wheel" to the GPU.

<div style="background-color: white; padding: 2px; margin-top: 10px; border-radius: 8px; text-align: center; border: 1px solid #eee;">
  <img src="https://github.com/hdimmfh/hdimmfh.github.io/blob/main/_data/blog-img-repo/img/gpu/network/gpu-initiated-networking.png?raw=true" 
    alt="GPU-Initiated Networking">
  <p style="margin-top: 15px; margin-bottom: 0px; padding: 0px; font-style: italic; color: #666;">Figure 2. GPU-centric with the GPU controlling NIC.</p>
</div>

- Direct NIC Control(1), (4): Notice that the red arrows for "Receive Packets" and "Send Packets" now originate directly from the CUDA Processing block. In a direct GPU-to-NIC configuration, the GPU can post work queue entries (WQEs) and ring the NIC doorbell.

> 🔗 For a deeper dive into the history and types of GPU data transfers, refer to:
> - [Related Paper(arxiv): GPU-Initiated Networking for NCCL](https://arxiv.org/abs/2511.15076/)
> - [NVIDIA Official Blog: DOCA GPUNetIO Blog](https://developer.nvidia.com/ko-kr/blog/realizing-the-power-of-real-time-network-processing-with-nvidia-doca-gpunetio/) 
> - [NVIDIA  Documentation: DOCA-GPUNetIO for Optimized Inferencing](https://docs.nvidia.com/doca/sdk/doca-gpunetio/index.html)


### 2-1. Seizing the Control-Plane
In a host-driven GPUDirect RDMA path, the payload moves directly between the NIC and GPU memory. The CPU submits the network operation after the relevant GPU work is ready. That handoff can add latency.

> 💡 A direct GPU-to-NIC path can remove that per-operation handoff:
> * Direct Access: GPU threads directly write to the NIC’s `Doorbell register` over the PCIe bus.
> * Kernel Initiation: Communication is triggered from within the CUDA kernel, allowing the GPU to send data as soon as it is generated without waiting for CPU coordination.

### 2-2. Implementation via DOCA & NCCL
DOCA GPUNetIO offers GPU-callable networking operations on supported hardware. The [NCCL GIN Device API](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2303/user-guide/docs/api/device_gin.html) is available from NCCL 2.28.7.
* **GDAKI:** The GPU submits operations directly to the NIC on supported configurations.
* **CPU proxy:** The GPU initiates the operation and a host proxy handles network progress. See [NCCL Host-Side Setup](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2303/user-guide/docs/api/device_setup.html) for the backend types.

---

## ③ Hardware Context: PCIe Switch P2P

On platforms like the **HPE ProLiant DL380a Gen11**, the **PCIe Switch Board** is the physical enabler. It allows Peer-to-Peer (P2P) traffic to "fold" at the switch level, preventing packets from ever reaching the CPU's Root Complex. A suitable PCIe topology can reduce traffic through the root complex in direct GPU-to-NIC configurations, including for **Mixture-of-Experts (MoE)** workloads.

---

## ⑤ TL;DR

- GPUDirect RDMA enables direct NIC access to GPU memory.
- NCCL GIN lets GPU kernels initiate network operations. The backend determines whether GPU submissions reach the NIC directly or use a CPU proxy.
- Direct GPU-to-NIC submission can reduce per-operation CPU overhead. Support depends on the backend, hardware, and topology.
