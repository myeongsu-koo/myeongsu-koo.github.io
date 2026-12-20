---
title: GPU Memory(2) — Data Paths
by: hdimmfh
date: 2025-11-07 10:55:00 +0900
categories: [GPU, GPU Network]
tags: [GPU, PCIe, BAR, Switch, RDMA, GDS, Memory]
---

🔍**GPU Memory Data Paths — How Bytes Actually Move**

In the [previous post]({% post_url 2025-11-06-GPUMemoryArchitecture %}),  
we explored **the structure of the GPU’s memory system** — how SMs, caches, controllers, and HBM stacks connect.  

![PCIe Switchs Fabric](https://github.com/hdimmfh/hdimmfh.github.io/blob/main/_data/blog-img-repo/img/gpu/network/pcie_switch_fabric.webp?raw=true)
*Figure 1. PCIe Switchs Fabric.*


Now it’s time to follow the **actual movement of data** through that structure.  
This post focuses on **how bytes travel** across the PCIe fabric, BAR mappings, and DMA engines  
— from CPU or NIC all the way into GPU VRAM and HBM.

Understanding these paths completes the picture:  
if the last article explained *where data can live*,  
this one shows *how it actually gets there.*

---

## ① PCIe Hierarchy Overview

```
Host CPU
 └─ Root Complex (RC)
      └─ PCIe Switch
            ├─ GPU (Endpoint)
            └─ NIC (Endpoint)
```

- **Root Complex (RC)** connects CPU/system memory to the PCIe fabric.  
- **PCIe Switch** routes transactions between devices (GPUs, NICs, NVMe).  
- Each endpoint has its own **BARs (Base Address Registers)**, exposing parts of its memory to the PCIe bus.

---

## ② Base Address Register (BAR) — The Window to Device Memory

**BAR (Base Address Register)** defines a memory window that maps a device’s internal memory into the PCIe address space.

![PCI BAR memory addresses](https://github.com/hdimmfh/hdimmfh.github.io/blob/main/_data/blog-img-repo/img/gpu/network/pcie_bar.png?raw=true)
*Figure 2. Device memory regions (BARs) are mapped into the same address space as system memory.*

Example for a GPU:
```
BAR0: MMIO control registers
BAR1: VRAM window (device memory space)
BAR2+: extended or configuration ranges
```

> BAR = a PCIe-visible window into GPU memory, not the memory itself.

When the CPU or another device writes to a BAR address,  
it’s actually sending packets over PCIe that get translated into GPU memory accesses.

---

## ③ PCIe Switch Fabric — The Router of Data

The **PCIe Switch** routes all transactions based on their target address range.  
Each downstream port corresponds to a device’s BAR region.

```
PCIe Switch
 ├─ Upstream Port → Root Complex
 ├─ Downstream Port 1 → GPU
 ├─ Downstream Port 2 → NIC
 └─ Downstream Port 3 → NVMe
```

When the CPU accesses a GPU BAR address,  
the switch simply forwards that PCIe **Transaction Layer Packet (TLP)** to the correct device.

> The switch doesn’t know what the data means — it only routes packets by address.

---

## ④ Local Node Transfers — CPU ↔ GPU

**Intra-node** data movement can use DMA or CPU accesses to a device BAR. The diagram shows a CPU write through a GPU BAR aperture.

```
CPU → PCIe Root Complex → PCIe Switch → GPU (BAR1 → VRAM)
```

1. The CPU issues an MMIO write to a mapped GPU BAR address.  
2. The PCIe controller wraps it into **TLPs** (Transaction Layer Packets).  
3. The switch forwards them to the GPU port.  
4. The GPU decodes the BAR address, resolves it to a VRAM offset,  
   and services the write.

> For a DMA-backed host-to-device copy, the CPU submits the transfer and a GPU copy engine can move the payload from host memory to VRAM.

In a supported **GPUDirect Storage (GDS)** configuration, an NVMe device can DMA directly into GPU memory and bypass the host staging buffer.

---

## ⑤ Peer-to-Peer Transfers — GPU ↔ GPU (Same Node)

Modern GPUs can also communicate directly over PCIe without CPU involvement.

```
GPU A ↔ PCIe Switch ↔ GPU B
```

- With supported PCIe P2P, a GPU can issue transactions that target memory mapped by the peer GPU.
- The PCIe fabric routes those transactions between GPUs.
- CUDA P2P and NCCL can use this path. Other systems may use NVLink or a different transport.

---

## ⑥ RDMA Transfers — GPU ↔ GPU (Across Nodes)

For **inter-node** transfers, the NIC becomes part of the data path.  
The NIC’s **DMA engine** accesses GPU memory via BAR, while another NIC mirrors the process remotely.

```
GPU A (VRAM)
   ↑
PCIe ←→ NIC A ──── RDMA Fabric ──── NIC B ←→ PCIe
                                               ↓
                                         GPU B (VRAM)
```

Steps:
1. The application or communication library registers a GPU buffer with the RDMA device. The peer uses the remote address and **rkey** to access the registered memory region.  
2. The NIC’s DMA engine performs PCIe reads/writes directly into that BAR region.  
3. The remote NIC does the same, completing **GPU↔GPU transfers** with no CPU copy.  

> The BAR provides a local PCIe mapping. The rkey authorizes remote access to the registered region, allowing direct transfers between GPU buffers.

---

## ⑦ The Full Data Path

```
Host Memory / Storage
   ↓
PCIe Root Complex
   ↓
PCIe Switch Fabric
   ↓
GPU BAR (PCIe-visible address)
   ↓
Memory Controller → HBM (Physical Data Store)
```

- A PCIe requester, such as a NIC performing DMA, issues a write to the mapped GPU address.
- The PCIe fabric routes the transaction to the GPU.
- The GPU resolves the BAR address and services the write through its memory subsystem.

Thus, bytes flow from **system or remote memory → PCIe fabric → GPU BAR → HBM stack**.

---

## ⑧ Why It Matters

In the [previous post]({% post_url 2025-11-04-CUDACommandPipeline %}),  
we saw how *commands* travel to tell the GPU *what* to do.  
In this post, we examined how *data* actually travels to where it’s needed.  

Together with [GPU Memory Architecture]({% post_url 2025-11-06-GPUMemoryArchitecture %}),  
these layers complete the story of **how commands and data meet** inside the GPU.

> Command Path = PFIFO → PBDMA → SMs  
> Data Path = PCIe BAR → DMA → Memory Controller → HBM

---

## Summary

| Path Type | Initiator | Mechanism | Example |
|------------|------------|------------|----------|
| CPU ↔ GPU | Host submits copy | GPU copy engine over PCIe | `cudaMemcpyAsync` |
| GPU ↔ GPU (local) | GPU | Peer access over PCIe or NVLink | NCCL / CUDA P2P |
| GPU ↔ GPU (remote) | NIC DMA | RDMA (registered GPU memory) | GPUDirect RDMA |

