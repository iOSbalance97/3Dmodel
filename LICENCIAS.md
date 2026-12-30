# Licencias de terceros

- MLX: MIT, Apple Inc.
- meshoptimizer: MIT, Arseny Kapoulkine (texto en Nucleo/terceros)
- xatlas: MIT, Jonathan Young (texto en Nucleo/terceros)
- stb_image_write: dominio público, Sean Barrett
- TripoSG (código y pesos): MIT, VAST-AI-Research. Partes adaptadas de Diffusers: Apache 2.0, Hugging Face
- DINOv2: Apache 2.0, Meta

```
# MIT License

# Copyright (c) 2025 VAST-AI-Research and contributors.

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE


```

## Aviso original de TripoSG

```
TripoSG
Copyright (c) 2025 VAST-AI-Research and contributors

This project includes code adapted from or integrating with the following projects:

Hugging Face Diffusers
Copyright 2024 HunyuanDiT Authors, Qixun Wang and The HuggingFace Team
License: Apache License 2.0
Source: https://github.com/huggingface/diffusers
Applies to: `triposg/models/transformers/triposg_transformer.py`, `triposg/models/attention_processor.py`, and `triposg/schedulers/scheduling_rectified_flow.py`.

RMBG (optional demo preprocessing only)
Copyright (c) BRIA AI
License: bria-rmbg-1.4 (non-commercial)
Source: https://huggingface.co/briaai/RMBG-1.4
Applies to: `scripts/briarmbg.py` and demo background removal in `scripts/inference_triposg.py`. Swap with a commercially licensed background remover (or pre-segmented RGBA inputs) for commercial use.

FlashVDM (optional opt-in decoder only; disabled by default)
Source: https://github.com/Tencent-Hunyuan/FlashVDM
Applies ONLY to: `triposg/flashvdm/` (opt-in via `use_flash_decoder=True`).
Notice: Tencent Hunyuan FlashVDM is licensed under the Tencent Hunyuan FlashVDM Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of “Tencent Hunyuan” are owned by Tencent or its affiliate.
See `triposg/flashvdm/LICENSE` for full terms (excludes the European Union, United Kingdom, and South Korea, and includes a 1M MAU commercial threshold).

diso (optional dependency for FlashVDM decoder only)
License: CC BY-NC 4.0 (non-commercial)
Source: https://github.com/SarahWeiii/diso
Required only when `use_flash_decoder=True`.

```
