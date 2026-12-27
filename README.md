# Machine Witchcraft - Creative Image Generation System

## Overview

This system provides a creative image generation workflow using:
- ExGram MCP for prompt generation
- Local Ollama for creative model access
- ComfyUI for image generation

## Setup Instructions

### Prerequisites

1. **Ollama** - Install from https://ollama.com/download
2. **Local ComfyUI** - Running on localhost:8188
3. **Python 3.10+** with virtual environment

### Setup Steps

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Start Ollama:
```bash
ollama serve
```

3. Load the Gemma 4 model:
```bash
ollama pull huihui_ai/gemma-4-abliterated:26b
```

4. Run image generation:
```bash
python3 generate_from_json.py --config prompt.json
```

## Usage

1. Create a prompt configuration file (e.g., `prompt.json`)
2. Run the MCP server to generate enriched prompts
3. Use the enriched prompts with ComfyUI for image generation

## Security

- All local connections use localhost only
- No external data transmission
- ComfyUI runs locally with no cloud dependencies

## Note

This system is designed for local creative work and requires proper setup of the underlying tools.