# Cloud GPU Cost Research (Mid-2026)

We researched cheaper alternatives to RunPod for self-hosting ComfyUI video models (like Wan 2.1 and CogVideoX). 

If we build the pipeline to handle occasional node preemption (via automatic retries), we can significantly drop our generation costs.

## Hardware Targets
- **24GB VRAM** (RTX 3090/4090): Sufficient for CogVideoX-5B and AnimateDiff.
- **80GB VRAM** (A100): Recommended for Wan 2.1 14B.

## Provider Comparison

| Provider | 24GB VRAM Cost | 80GB VRAM Cost | Reliability |
| :--- | :--- | :--- | :--- |
| **RunPod (Current)** | ~$0.44/hr | ~$1.89/hr | High (Datacenter) |
| **Vast.ai** | ~$0.15 - $0.25/hr | ~$0.50 - $0.90/hr | Low (Community P2P) |
| **TensorDock** | ~$0.20 - $0.40/hr | ~$1.50 - $2.50/hr | Medium-High (Aggregator) |

## Recommendation
Switch the target backend for the `ComfyUIVideoBackend` from RunPod to **Vast.ai** for a 60-70% cost reduction, provided we add robust error-handling/retry logic in the agent loop to handle node drops. There are no cloud video APIs cheaper than the open-source + Vast.ai route.
