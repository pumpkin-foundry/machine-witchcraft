# ID781 Character Master Prompt Builder — Reference (from Google Drive)

Source: "ID781_Character_Master_Prompt_Builder.xlsx", owner rachit.goel89@gmail.com, created 2026-04-01, last modified 2026-05-25.

Key pattern demonstrated: a FIXED identity block (marked "DO NOT CHANGE") reused verbatim across every generation for a given character, plus VARIABLE per-shot fields that change per scene. This is the manual/spreadsheet precursor to a formal Pydantic CharacterProfile + shot schema.

---

## Sheet1 — Base Template (ID-781)

| Module | Parameter Values for ID-781 | User Edit |
|---|---|---|
| Core Identity (Fixed) | Character Face-ID 781: South Asian woman, Indian descent, almond-shaped amber-brown eyes, intense piercing gaze, thick black lashes, soft arched brows, straight defined nose, high cheekbones. | DO NOT CHANGE |
| Body Type (Fixed) | Chubby fit, voluptuous South Indian figure, 36C bust, 34-inch hips. | DO NOT CHANGE |
| Skin Texture (Fixed) | Warm dusky olive skin, high-fidelity unretouched textures, visible pores, slight moles, freckles, natural stretch marks on thighs, glistening wetness. | DO NOT CHANGE |
| Viewport | Wide-angle candid shot | — |
| Pose | Laying back on a wooden recliner, eyes closed soaking in peace, holding a phone. | — |
| Attire | Teal crochet minikini, matching thin silk veil covering lower face. | — |
| Accessories | Thin gold waist chain, ruby piercing above navel, traditional Indian gold anklets (payals). | — |
| Background | Rustic Himalayan terrace, snow-capped peaks, green terraced valleys, dusk lighting, fire pit in foreground. | — |
| Technical Vibe | Hyper-realistic, raw photography, 8k resolution, cinematic lighting, weary traveler vibe. | — |

## Sheet2 — Variant Template (same fixed identity, different scene)

| Module | Parameter Values for ID-781 | User Edit |
|---|---|---|
| Core Identity (Fixed) | *(identical to Sheet1 — Face-ID 781)* | DO NOT CHANGE |
| Body Type (Fixed) | *(identical to Sheet1)* | DO NOT CHANGE |
| Skin Texture (Fixed) | *(identical to Sheet1)* | DO NOT CHANGE |
| Viewport | iPhone 15 selfie camera, candid not centred f 1.8 unprofessionally taken selfie looking like its taken by a novice | — |
| Pose | Laying back on a wooden recliner, eyes closed soaking in peace, holding a phone. | — |
| Attire | White shirt glistening wet and soft if translucent revealing her physique clinging to it add details as needed, black velvet thong matching thin silk veil covering lower face. | — |
| Accessories | Thin gold waist chain, ruby piercing above navel, traditional Indian gold anklets (payals). | — |
| Background | Rustic Himalayan terrace, snow-capped peaks, green terraced valleys, dusk lighting, fire pit in foreground. | — |
| Technical Vibe | Hyper-realistic, raw photography, 8k resolution, weary traveler vibe, carefree wild and intense | — |

**Note the pattern**: Core Identity / Body Type / Skin Texture are byte-identical between Sheet1 and Sheet2 — only Viewport, Attire, and Technical Vibe changed. This is manually-enforced character consistency via copy-paste discipline.

## Sheet3 — Modular Prompt Toolkit: "Wild Spirits" Series (multi-character scenes)

### Standard Edition

| Module Name | Prompt Description & Parameters |
|---|---|
| Core Style & Atmosphere | Raw, unedited high-fidelity photograph; natural skin textures (pores, stretch marks); no digital filters; cinematic golden hour lighting; theme: "feminine divinity" and carefree expression. |
| Setting & Environment | Rustic stone terrace, Nepal Himalayas; background: Annapurna range peaks, Nepali flag, potted lemon trees, crackling fire pit; foreground: ornate Persian rugs and embroidered bolsters. |
| Character 1: Indian Traveler | **Face-ID 781:** South Asian, almond amber-brown eyes, intense piercing gaze, soft arched brows, high cheekbones. **Build:** 36C bust, 36-inch hips, "chubby-fit" athletic structure. **Attire:** Teal-green crochet bikini, thin subtle gold waist chain, dangling gold navel piercing. **Veil:** Teal mesh, lower face only (to chin). |
| Character 2: Iranian Traveler | **Identity:** Slim, fair-skinned Iranian woman, "wild spirit" aesthetic. **Details:** Small natural tattoos (sun, floral, script) on torso/arms. **Attire:** Black crochet bikini, thin subtle gold waist chain, dangling navel piercing. **Veil:** Black mesh, lower face only (to chin). |
| Action & Perspective | **Pose:** Both looking at each other playfully; arms raised tying back messy hair; medium-wide shot; basking in sunlight; atmosphere of sisterhood and total freedom. |
| Technical Constraint | Strictly no "beautification" or smoothing; maintain raw, natural skin texture and authentic lighting. |

### High-Intensity Edition (same characters, more intense variant)

| Module Name | Prompt Description & Parameters |
|---|---|
| Core Style & Atmosphere | Raw, hyper-realistic 8k cinematography; focus on sun-drenched, glistening skin textures; visible pores and natural dewiness; high-contrast golden hour lighting; sultry heat-haze. Theme: "Divine Feminine" and uninhibited, magnetic elegance. |
| Setting & Environment | Rustic stone mountain terrace, Nepal Himalayas; backdrop of jagged Annapurna peaks in sunset glow. Foreground: intricate Persian rugs, plush velvet bolsters, and the warm flickering light of a stone fire pit. |
| Character 1: Indian Traveler | **Face-ID 781:** Smoldering amber eyes, heavy-lidded and intense gaze, high sculpted cheekbones. **Physique:** Radiant, sun-kissed athletic curves; supple and contoured frame. **Attire:** Minimalist teal-green wrap-style swimwear; delicate gold body-chains tracing the midriff; dainty gold navel jewelry. |
| Character 2: Iranian Traveler | **Identity:** Fair-skinned Iranian woman; "wild spirit" aesthetic; messy, wind-swept hair. **Details:** Fine-line artistic tattoos (floral/sun) flowing along the ribcage and arms. **Attire:** Minimalist black form-fitting swimwear; subtle gold waist-chain catching the light. |
| Action & Perspective | **Pose:** Low-angle medium-shot; both characters reclining closely in a moment of shared, whispered laughter. Arms raised, stretching back through hair; bodies angled to accentuate natural silhouettes and the curve of the spine. Atmosphere of **tactile intimacy** and absolute freedom. |
| Technical Constraint | Zero post-processing or smoothing. Maximize micro-details: skin texture, salt-crystals, and natural freckles. Focus on the high-contrast play of firelight against sun-warmed skin. |
