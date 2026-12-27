# Social Media Research — AI Video Content Landscape (August 2026)

## Part 1: Accounts to Study

### Category A — Surreal / Photorealistic / AI Brainrot

| Handle | Platform | Followers | Content Style | Tools (if known) | Notes |
|--------|----------|-----------|---------------|-----------------|-------|
| @iva_ai_popsurreal (Suzan Valois) | Instagram | 408K | Dreamlike, high-color surrealism. Femininity, sci-fi, uncanny beauty. | N/D | High-engagement editorial AI art |
| @cloudlando | TikTok | N/D | Italian Brainrot — absurd surreal creatures + pseudo-Italian VO | AI image gen + TTS | Active in #italianbrainrot #aiart #surrealhumor |
| Italian Brainrot genre (no single dominant account) | TikTok | Billions of cumulative views | Absurd AI creatures (Tralalero Tralala, Bombardino Crocodilo) + Subway Surfers background + synthesized Italian VO | Revid AI, StoryShort, Media.io, ComfyUI | Volume-first strategy: 5-10 videos/day per creator |
| Neural Visions | Instagram | N/D | AI-driven photography, extreme detail, color/texture pushing | N/D | Curated high-quality still + video |
| APOKI | Instagram + TikTok | Multi-platform | Virtual artist, music videos, magical/surreal environments | N/D | Virtual influencer model |
| Glorb (TheSoul Publishing) | TikTok | Large (corporate-backed) | 3D cartoon, satirical rap, absurdist humor | Studio production | Corporate AI influencer, instructive for format |

**Why Italian Brainrot matters for Machine Witchcraft:**
- Surreal, non-photorealistic characters outperform photorealistic AI video in virality
- Algorithm weights DM shares — "beautiful absurdity" drives shares more than realism
- Zero marginal cost per video makes volume strategy viable
- This is the same structural niche as "cute animals doing human things" — both run on character + absurd situation

### Category B — Cute Animals Doing Human Things

No single dominant named account dominates this niche — it's category-driven rather than creator-driven.

**Viral content types confirmed trending in 2026:**
- AI dogs performing choreography (Sora 2 viral clips)
- Cats playing instruments (drums, guitar, piano) with cinematic lighting
- Animals in "human lives" and "Animal Multiverse" concept videos
- Dancing animal loops — AI dog/cat left-right dance variants
- Hyper-realistic cats performing outside owners' doors mid-task

**Discovery paths:** TikTok hashtags: `#aianimals`, `#aianimalvideo`, `#cuteanimalai`, `#aidog`, `#aicat`. Instagram: same hashtag search.

**Tools top creators use:** Sora 2 (OpenAI, restricted), AnimateDiff + ComfyUI (unrestricted), CapCut AI templates (mainstream non-technical creators), Runway Gen-3 (quality but censored).

---

## Part 2: Instagram Graph API

**Bottom line: Instagram's official API CANNOT be used for competitor/public account research at scale.**

### What requires a Business/Creator account + approved Meta App:
- All API access requires your account to be a Facebook-linked Business or Creator account
- App must be submitted to Meta app review and approved for each permission scope
- Access tokens expire and must be refreshed

### Endpoints available (own account only):
- `GET /me` — your own profile fields
- `GET /me/media` — your own posts/reels (id, media_type, permalink, timestamp, like_count, comments_count)
- `GET /me/insights` — reach, impressions, engagement for your own account
- `GET /{ig-media-id}/insights` — per-post metrics (own content only)

### Business Discovery API (the only "competitor" endpoint):
- `GET /{ig-user-id}?fields=username,followers_count,media_count,biography,website`
- Retrieves limited public fields from **other** Business/Creator accounts ONLY (not personal)
- Cannot access follower lists, engagement history, or post-level metrics of other accounts
- Requires your own Business account with a linked Facebook Page

### Rate limits:
- 200 calls/hour per user token (Business Discovery included)
- Graph API overall: 200 req/hour per token

### Python library:
- `facebook-sdk` (official but dated) or raw `httpx` — most teams use `httpx` directly with token management

### Unofficial/scraping approach:
- `instagrapi` (Python) — reverse-engineered private API. **Working in 2026** but banned by Meta ToS. Account ban risk on bulk use.
- Paid data providers (Phyllo, SocialBlade, Modash) have licensed data agreements and are lower risk for read-only research

**Recommendation:** Use Phyllo or SocialBlade API for competitor data. Use official Graph API only for managing/publishing to your own account.

---

## Part 3: TikTok Research API

**Bottom line: TikTok Research API is academic-only. Not available for commercial use.**

### Official Research API:
- Requires **institutional affiliation** (university or qualifying non-profit in US, EEA, UK, Switzerland, or Brazil)
- Non-commercial research proposals required
- Approval takes ~4 weeks
- Rate limit: 1,000 requests/day, 100,000 records/day
- **Commercial platforms explicitly excluded** per TikTok FAQ

### TikTok for Developers (commercial path):
- Creator Marketplace API — manages your own TikTok Business account content/analytics
- Login Kit — OAuth for user-authenticated apps
- No public data discovery API for arbitrary accounts

### Unofficial/scraping approaches (2026 status):

| Tool | Status | Method | Risk |
|------|--------|--------|------|
| `TikTokApi` (davidteather, GitHub) | **Working** but break-fix | Playwright + `ms_token` cookie | ToS violation; account/IP ban risk |
| PyktTok | Partially working | Browser endpoint simulation | Same risk |
| Direct hydration scrape | Working | `httpx` + parse `__UNIVERSAL_DATA_FOR_REHYDRATION__` script tag | Fragile, no auth needed for public pages |
| Third-party APIs (ScrapeBadger, SocialCrawl, Octoparse) | Working | Licensed data or proxy networks | Paid; reduces legal risk |

**Recommendation for Machine Witchcraft research use:** Use `TikTokApi` (davidteather) with a dedicated research account and residential proxy rotation. Install: `pip install TikTokApi` + `playwright install`. For production monitoring, budget for a third-party data API (~$50-200/month).

---

## Part 4: Burner Account Setup

### Instagram (2026):
- **Phone number required** — email-only registration no longer works as of mid-2025
- Virtual phone numbers: SMS-Activate ($0.10-0.50/number), SMSPool, Hushed — **work but declining success rate** as Instagram improves detection
- Setup must be manual (no programmatic account creation — Meta's bot detection is robust)
- Use fresh browser profile (Firefox container or dedicated Chrome profile) + VPN or residential proxy
- Space account creations: max 1-2 accounts per IP per week to avoid flag clusters
- A burner account (no Business upgrade) CAN: browse public posts/reels, follow accounts, view hashtag pages, use basic Graph API read scopes with Business Discovery IF upgraded
- A burner account CANNOT: access Graph API at scale, get approved for app permissions, avoid detection on bulk scraping

### TikTok (2026):
- Email-only signup still works for TikTok (phone optional at signup, may be required for certain features)
- Simpler than Instagram — less aggressive bot detection for account creation
- VPN recommended for IP separation from main account
- A research-only TikTok account can browse public video data and be used as the cookie source for `TikTokApi` scraping

### Practical setup for research:
1. Create TikTok account with temp email (TempMail.org) — no phone needed
2. Browse normally for 24-48 hours to establish baseline behavior before scraping
3. Export `ms_token` cookie from that session for `TikTokApi`
4. For Instagram: use SMS-Activate for a one-time number, fresh browser profile, VPN

---

## Part 5: Uncensored Video Generation — The Problem and Solution

### The problem:
- **All mainstream cloud APIs block uncensored content** (Runway, Kling, Pika, Luma, Veo 2 — no exceptions)
- **Local Mac (M5 Pro) cannot run video generation** — no NVIDIA GPU, Metal/MPS not supported by video gen models
- This leaves only one path: **self-hosted on cloud GPU (RunPod)**

### The solution: RunPod Secure Cloud + ComfyUI video nodes

| Model | VRAM | L4 (24GB) | A100 (80GB) | Cost/clip | Quality |
|-------|------|-----------|-------------|-----------|---------|
| AnimateDiff Evolved | 8-16GB | ✅ comfortable | ✅ | ~$0.02-0.04 | Stylized, animated — best for "cute animals" loops |
| CogVideoX-5B | ~24GB | ✅ tight | ✅ | ~$0.15-0.25 | Photorealistic, best uncensored quality |
| WanVideo 1.3B | 8GB | ✅ comfortable | ✅ | ~$0.06 | Good motion, 480p |
| WanVideo 14B | 40-65GB | ❌ won't fit | ✅ | ~$0.80-1.50 | Best quality overall, expensive |
| LTX Video 2.0 | ~12GB | ✅ | ✅ | ~$0.05 | New in 2026, fast, good quality |

**Use Secure Cloud (on-demand), NOT Spot instances** — a preempted 5-10 minute video job loses the entire generation.

### Recommended setup for uncensored video:
- **RunPod Secure Cloud L4** (24GB, $0.44/hr on-demand): AnimateDiff + CogVideoX-5B
- ComfyUI video workflow JSON (same pattern as existing image workflows)
- Real-ESRGAN node for upscaling 720p → 1080p
- FILM VFI node for frame interpolation → 60fps

### For safe/viral content (cute animals, dancing Godzilla):
- **Hailuo/MiniMax API** — cheapest real API ($0.04-0.08/s), moderate content policy (passes animals, comedy, absurdism)
- Fallback: Luma Dream Machine for higher quality photorealism

### Audio layer:
- **ElevenLabs Sound Effects API** for meme SFX
- **Stability Audio API** for background music ($0.20/track flat)
- **MusicGen (Meta, self-hosted)** — 8GB VRAM, can co-run on same L4 as AnimateDiff
- ffmpeg merge: `ffmpeg -i video.mp4 -i audio.mp3 -c:v copy -c:a aac -shortest output.mp4`

---

## Summary: Recommended Stack

| Use Case | Backend | Cost | Notes |
|----------|---------|------|-------|
| Cute animals / viral safe | Hailuo API | $0.06-0.08/10s | Real API, moderate policy |
| Surreal brainrot (safe) | AnimateDiff on L4 | $0.02-0.04/clip | Stylized, unlimited |
| Uncensored artistic | CogVideoX-5B on L4 | ~$0.20/10s | Self-hosted = no filter |
| Meme SFX | ElevenLabs | ~$0.12/min | Clean API |
| Background music | Stability Audio | $0.20/track | Official API |
| Competitor research | TikTokApi + residential proxy OR SocialCrawl API | $0-200/month | ToS gray area |
| Instagram research | SocialBlade / Phyllo API | $50-200/month | Licensed data |
