# Deep Analytical Research: AI Video Generation for Machine Witchcraft

This document explores the integration of AI video generation into the Machine Witchcraft pipeline. It provides a deep dive into API ecosystems, self-hosted architectures, audio generation, viral content strategies, and architectural recommendations for supporting dual-use cases: safe viral content and uncensored artistic content.

---

## Section 1: Video API Deep Dive

The cloud API ecosystem in mid-2026 is highly fragmented, with clear bifurcations between strict safety-filtered Western models and more permissive (but politically strict) Chinese models.

### Runway Gen-3 Alpha (and Gen-4.5)
- **API Endpoint:** RESTful (`POST /v1/video/generate`), polling required (`GET /v1/video/tasks/{id}`).
- **Authentication:** Bearer Token (API Key).
- **Input Types:** Text-to-Video (T2V), Image-to-Video (I2V). Audio-conditioned lip-sync supported on newer Gen-4 branches.
- **Content Moderation:** Extremely strict. Blocks all nudity, extreme violence, and many copyright terms. Will fail with `SAFETY_REJECTION`. Cannot do artistic nudity.
- **Pricing:** $0.01 per credit. Standard 10s video costs ~$0.15/sec ($1.50 per clip).
- **Rate Limits:** Enforced via concurrent task limits rather than RPM. Standard tiers allow 2-5 concurrent jobs.
- **Output:** MP4 (H.264), 720p/1080p, 24fps.
- **Latency:** ~60-90 seconds for a 5-second generation.
- **SDK:** Official Node.js and Python SDKs available.
- **Failures:** 429 (Throttled/Queued), 400 (Safety Rejection).

### Kling AI (Kling 3.0, transitioning from 1.6)
- **API Endpoint:** RESTful, asynchronous workflow (submit job, poll status).
- **Authentication:** Bearer Token.
- **Input Types:** T2V, I2V. Excellent motion brush controls via API.
- **Content Moderation:** Politically strict, but moderately permissive on edgy humor/mild violence. Blocks explicit pornography.
- **Pricing:** Prepaid credit system, equates to ~$0.08/sec for standard 720p.
- **Rate Limits:** Burst-friendly, but queuing increases rapidly under load. No hard RPM, bound by concurrency rules.
- **Output:** MP4, 720p/1080p, up to 120s max duration.
- **Latency:** ~45-70 seconds for a 5-second generation.
- **SDK:** Raw HTTP dominant; some third-party Python wrappers.

### Pika 2.2
- **API Endpoint:** Mostly via aggregators (Fal.ai, Picsart API).
- **Input Types:** T2V, I2V, Lip-sync audio.
- **Content Moderation:** Strict filters.
- **Pricing:** $0.20 to $0.45 per 5-second clip (usage-based on Fal.ai).
- **Output:** MP4, 1080p natively, 24fps.

### Luma Dream Machine (Ray3.2 / Uni-1.1)
- **API Endpoint:** Luma Agents API (RESTful).
- **Input Types:** T2V, I2V, V2V, Keyframe interpolation.
- **Pricing:** Pay-as-you-go. ~$0.45 - $0.90 for a 10s SDR generation. HDR costs 2x.
- **Output:** MP4 (SDR/HDR), EXR available at premium. 5s chunks extended sequentially.
- **Latency:** ~30-50 seconds for 5s SDR.

### Hailuo / MiniMax Video-01 (and H3/02)
- **API Endpoint:** RESTful.
- **Input Types:** T2V, I2V.
- **Pricing:** $0.08/sec for 768p; $0.13/sec for 2K (H3 model).
- **Content Moderation:** Moderately permissive. Excellent at high-motion anime and stylization.

### CogVideoX 1.5 & WanVideo (Wan 2.1)
- **API Endpoint:** Self-hosted (see Section 2). Uncensored.

---

## Section 2: Self-Hosted ComfyUI Video (RunPod)

For the **uncensored artistic content** use case, self-hosting is mandatory. RunPod provides the infrastructure via ComfyUI instances.

### ComfyUI Node Packs & VRAM Requirements
1. **AnimateDiff Evolved:** 
   - Uses V3 motion modules + SDXL checkpoints. 
   - Highly stylized, extremely mature workflow.
   - **VRAM:** ~12-16GB. Runs flawlessly on a 24GB L4 instance.
2. **CogVideoX (2B vs 5B):**
   - **2B:** ~10-12GB VRAM. Fast, but lower temporal coherence.
   - **5B:** ~18GB VRAM. Superior realism. Fits on an L4, runs exceptionally fast on an A100.
3. **WanVideo (Wan 2.1):**
   - **1.3B:** ~4-6GB VRAM (GGUF quantized).
   - **14B:** ~24GB VRAM recommended. The absolute state-of-the-art open-source model. Requires custom ComfyUI wrapper nodes and heavy system RAM (32GB+) for T5 text-encoder offloading.

### Upscaling & Smoothing
Raw generations from open models are often 480p or 720p. The workflow must include:
- **Spatial Upscaling:** `Real-ESRGAN` nodes to upscale frames to 1080p/4K.
- **Temporal Smoothing:** `FILM VFI` (Frame Interpolation for Large Motion) node to up-sample from 14fps/24fps to buttery 60fps.

### RunPod Cost Estimation
- **L4 Instance ($0.44/hr):** A 5-second 14B WanVideo clip + upscaling takes ~3 minutes. Cost per video: **$0.022**.
- **A100 80GB Instance ($1.89/hr):** Takes ~1 minute. Cost per video: **$0.031**.
*Self-hosting is 10x to 50x cheaper than cloud APIs but requires workflow orchestration.*

---

## Section 3: Audio Generation Deep Dive

To make viral shorts (TikTok/Reels), audio must be programmatically matched to the generated video.

- **ElevenLabs Sound Effects API:**
  - **Endpoint:** `POST /v1/sound-generation`
  - **Input:** Text prompt (e.g., "Cinematic bass drop, wet squish, heavy reverb").
  - **Pricing:** 40 credits per second of specified duration, or 200 credits for AI-determined length. (~$0.12/minute).
  - **Output:** WAV/MP3. Highly viral for meme sound effects.
- **Suno API:** 
  - Official API is B2B/Enterprise. Developers rely on third-party unofficial wrappers (high risk of breakage) or stable alternatives for music generation.
- **Stability Audio API:**
  - Official REST API. Generates full backing tracks up to 3 minutes.
  - Pay-per-track pricing.
- **MusicGen (Meta - Open Source):**
  - **VRAM:** ~8GB. Can run simultaneously on the same ComfyUI RunPod L4 instance alongside video generation.
  - **Syncing:** Use Python's `ffmpeg-python` or `subprocess.run(['ffmpeg', '-i', 'video.mp4', '-i', 'audio.wav', '-c:v', 'copy', '-c:a', 'aac', 'output.mp4'])`. 

---

## Section 4: Viral Content Analysis (TikTok/Reels 2026)

The algorithm in 2026 prioritizes **watch time and rewatches (retention > vanity metrics)**. 

### Structural Patterns
- **Beautiful Absurdity:** Standard hyper-realistic AI is dead. Viral content requires surrealism (e.g., animals doing complex physics, "Italian Brainrot" narratives, impossible transitions).
- **The 3-Second Rule:** Zero intro. The hook must visually confuse or delight the user by frame 15.
- **The Loop:** Videos that end exactly on the visual frame they began with force an accidental rewatch, skyrocketing algorithm placement.
- **Format:** 9:16 vertical, 1080p. Duration: 15 to 30 seconds.
- **Dynamic Captions:** Since 85% watch muted, word-by-word kinetic typography (rendered via FFMPEG or API) is absolutely mandatory for retention.

---

## Section 5: Architecture Recommendation

This requires extending the current pipeline in **Plan 3**.

### Python Class Hierarchy
```python
from pydantic import BaseModel
from pathlib import Path
from typing import Protocol, Optional

class VideoJobSpec(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = ""
    duration_sec: int = 5
    resolution: str = "1080x1920"
    content_rating: str  # "safe", "edgy", "explicit"
    audio_prompt: Optional[str] = None
    seed: int = 42

class VideoGenerationBackend(Protocol):
    async def generate_video(self, spec: VideoJobSpec) -> Path: ...
    async def check_status(self, job_id: str) -> str: ...

# Implementations:
class LumaAPIBackend: ...      # Used for photorealistic, safe viral content
class ComfyUIVideoBackend: ... # Used for uncensored Wan2.1/AnimateDiff content
```

### Content Routing Logic
The ReAct planner LLM determines the `content_rating`.
- **IF `rating == "safe"`**: Route to `LumaAPIBackend` or `KlingBackend` (fast, photorealistic, high viral appeal).
- **IF `rating IN ["edgy", "explicit"]`**: Route to `ComfyUIVideoBackend` via RunPod API (bypasses safety filters, uses local Wan 2.1).

### ReAct Loop Changes
Add a new tool `generate_viral_video(scene, characters, rating)` which triggers the router. The ReAct agent receives the final `.mp4` path.

### Database Schema
Do not alter the existing `image_jobs` table. Create a new `video_jobs` table with columns: `id`, `session_id`, `backend_used`, `duration`, `cost_estimate`, `s3_path`, `status`.

**Implementation Estimate:** ~7 to 10 developer-days to implement the `VideoJobSpec`, two backends, FFMPEG audio muxing, and ComfyUI workflow JSON templating.

---

## Section 6: Risk & Limitations

1. **Cloud API ToS Purges:** Runway and Luma regularly update their safety classifiers. Prompts that worked yesterday for "edgy comedy" might trigger account bans tomorrow. 
2. **RunPod Reliability:** L4 instances are stable, but if using Spot instances to save money, preemption during a 3-minute Wan 2.1 render will lose the video. Implementing robust retry logic with exponential backoff in the `ComfyUIVideoBackend` is critical.
3. **Storage Costs:** A 15-second 1080p 60fps MP4 is ~50MB. At 100 videos/day, that is 5GB/day (1.8TB/year). AWS S3 standard storage will cost ~$40/month just for hosting. Moving older viral assets to S3 Glacier Deep Archive after 30 days is required.
4. **Copyright Risk:** Generating copyrighted characters (e.g., Disney) doing absurd things is technically fair use parody, but social media platforms use automated DMCA takedowns. The pipeline should append a subtle disclaimer watermark or rely on original AI-generated OC (original character) consistency using LoRAs.
