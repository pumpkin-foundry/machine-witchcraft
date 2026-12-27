# Multi-Stage FLUX Workflows & LoRA Bleeding in ComfyUI

## 1. Multi-Stage Architectures
Advanced users handling FLUX typically structure their workflows in 2-pass or 3-pass configurations to balance high VRAM requirements and generation quality.
- **Pass 1 (Base Generation):** Generates the overall composition using FLUX at a lower step count or lower resolution. This establishes the structural elements of the image without overloading memory.
- **Pass 2 (Refinement / Inpainting):** Uses Regional Prompters or Masking to target specific areas (like faces or hands). In this pass, the base image is loaded, and specific elements are regenerated or refined with localized conditioning.
- **Pass 3 (Detailing / Upscaling):** A final pass, often utilizing tools like `FaceDetailer` or an upscaler (e.g., 4x UltraSharp) combined with a low denoise FLUX pass or even SDXL, to inject high-frequency details (pores, skin texture) without altering the global composition.

To manage FLUX's heavy VRAM usage, modular workflows are standard. Users employ nodes (like `rgthree`'s mute/bypass groups) to toggle stages on and off, preventing OOM crashes by ensuring ComfyUI only loads the models necessary for the active pass.

## 2. Face Preservation Strategies
When injecting heavy Skin Detail or Anatomy LoRAs, these LoRAs often "bleed," altering the character's core identity or facial structure. 
- **Native LoRA Masking (Modern Standard):** Instead of global LoRA loading, use ComfyUI’s native `Create Hook LoRA` or `Create Hook Model as LoRA`. These nodes restrict the LoRA's influence mathematically to a defined masked area, preventing it from touching the face if you are detailing the body, or vice versa.
- **FaceDetailer Inpainting (Impact Pack):** The most reliable method for face preservation. Generate the base image *without* the heavy skin/anatomy LoRA (or at very low strength). Then, pass the image to `FaceDetailer`. It auto-masks the face, crops it, and performs a localized re-sample. During this re-sample, you load the character identity LoRA strongly, locking the face in. 
- **Attention Masking:** Using IP-Adapter with attention masking forces the identity influence only on the face region, leaving the rest of the image free for anatomical LoRAs.

## 3. Weight Management in Stages
Proper denoise and weight management are critical to avoid the "plastic skin" effect typical of FLUX without distorting anatomy.
- **Dropping Base LoRAs:** In the detail pass, it is common to drop the global style or base character LoRAs if they interfere with skin texture, relying instead entirely on Skin Detail LoRAs (e.g., community-trained Flux Skin Detail/Texture LoRAs) inside the masked region. If the character LoRA is kept to preserve identity, it is usually isolated within the `FaceDetailer` pipe.
- **Denoise Strengths:** When using `FaceDetailer` or a secondary skin detailing pass, standard denoise values range from **0.4 to 0.6**.
  - *Too high (>0.6):* The face/anatomy will hallucinate or lose the original character identity.
  - *Too low (<0.4):* The skin detail LoRA won't have enough freedom to generate pores and imperfections.
- **CFG Adjustments:** Lowering the CFG (around ~3.3) during the detail pass helps FLUX produce more natural, less "plastic" textures.

## 4. Specific Nodes & Industry Standards
The following custom nodes are considered essential for these advanced multi-stage workflows:
- **Impact Pack (`FaceDetailer`):** The absolute industry standard for face preservation and localized detailing. It uses `ultralytics` bbox/segm models to find the face and route it through a `DetailerPipe`.
- **Impact Pack (Regional Samplers):** Used for dividing the latent space and feeding different conditioning (and LoRAs) to different subjects in multi-person scenes.
- **Native ComfyUI Hooks (`Create Hook LoRA`):** Introduced recently in ComfyUI to natively mask and schedule LoRA weights, which is the most robust way to prevent LoRA bleeding.
- **rgthree Nodes:** Used for workflow management, specifically muting/bypassing entire groups of nodes to manage VRAM efficiently between the passes.
- **Segment Anything (SAM):** Often combined with Impact Pack for highly precise, auto-generated masks of specific subjects or body parts when standard bounding boxes aren't accurate enough.
