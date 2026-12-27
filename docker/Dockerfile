# Machine Witchcraft ComfyUI Pod Image (Inc 1, spec 3.1)
# Exposed ports: 22/tcp ONLY. ComfyUI binds 127.0.0.1:8188.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      tini openssh-server git curl ca-certificates libgl1 libglib2.0-0 \
    && mkdir -p /var/run/sshd \
    && rm -f /etc/ssh/ssh_host_* \
    && rm -rf /var/lib/apt/lists/*

# Install uv and Python 3.12 virtualenv independent of Mac's 3.14.
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/opt/venv/bin:/root/.local/bin:${PATH}"
RUN uv venv /opt/venv --python 3.12

# python3 for SSH sessions: sshd builds a fresh environment (the ENV PATH above does not apply),
# and the CUDA base image ships no python3. A symlink to the venv python would NOT activate the
# venv (verified: sys.prefix falls back to the base install), so install an exec wrapper and put
# the venv on PATH for PAM (/etc/environment), sshd (SetEnv) and login shells (profile.d).
RUN printf '#!/bin/sh\nexec /opt/venv/bin/python3 "$@"\n' > /usr/local/bin/python3 \
    && chmod +x /usr/local/bin/python3 \
    && echo 'PATH="/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"' > /etc/environment \
    && printf 'export PATH=/opt/venv/bin:$PATH\n' > /etc/profile.d/mw-venv.sh \
    && mkdir -p /etc/ssh/sshd_config.d \
    && echo 'SetEnv PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin' > /etc/ssh/sshd_config.d/10-mw-path.conf

WORKDIR /opt
COPY docker/comfy.lock /opt/comfy.lock
COPY docker/patches /opt/patches
COPY docker/clone_from_lock.py /opt/clone_from_lock.py

# Clone pinned ComfyUI + custom nodes from comfy.lock and apply patches.
RUN /opt/venv/bin/python /opt/clone_from_lock.py

# Install PyTorch CUDA 12.4 + ComfyUI + node-pack deps (Impact-Pack without sam2; onnxruntime-gpu ONLY).
RUN uv pip install --python /opt/venv/bin/python \
      torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 \
    && uv pip install --python /opt/venv/bin/python -r /opt/ComfyUI/requirements.txt \
    && grep -vi 'sam2' /opt/ComfyUI/custom_nodes/ComfyUI-Impact-Pack/requirements.txt > /tmp/impact_reqs.txt \
    && uv pip install --python /opt/venv/bin/python -r /tmp/impact_reqs.txt \
    && uv pip install --python /opt/venv/bin/python \
      -r /opt/ComfyUI/custom_nodes/ComfyUI-PuLID-Flux/requirements.txt \
      -r /opt/ComfyUI/custom_nodes/ComfyUI-KJNodes/requirements.txt \
      ultralytics dill \
      onnxruntime-gpu \
    && uv pip uninstall --python /opt/venv/bin/python onnxruntime \
    && uv pip install --python /opt/venv/bin/python --reinstall onnxruntime-gpu \
    && rm -f /tmp/impact_reqs.txt

# Single-onnxruntime assertion (spec 3.1): fail build if CPU onnxruntime is also installed.
RUN /opt/venv/bin/python -c "import importlib.metadata as md; pkgs={d.metadata['Name'].lower() for d in md.distributions() if d.metadata['Name']}; assert 'onnxruntime-gpu' in pkgs and 'onnxruntime' not in pkgs, pkgs"

COPY docker/extra_model_paths.yaml /opt/ComfyUI/extra_model_paths.yaml
COPY docker/mw-watchdog /usr/local/bin/mw-watchdog
COPY docker/mw-hash /usr/local/bin/mw-hash
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/mw-watchdog /usr/local/bin/mw-hash /usr/local/bin/entrypoint.sh \
    && /usr/local/bin/mw-watchdog --self-test \
    && /usr/local/bin/mw-hash --self-test

EXPOSE 22
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
