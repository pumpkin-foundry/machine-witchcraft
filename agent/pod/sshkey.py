"""Load and validate the SSH PUBLIC key a pod must trust (billing guard).

A pod whose sshd never starts is unreachable but keeps billing; docker/entrypoint.sh refuses to
start sshd without MW_SSH_PUBKEY or PUBLIC_KEY. So ``pod up`` must hand the pod a key it can
verify locally, or refuse before creating anything.
"""

from __future__ import annotations

import base64
import binascii
import logging
from pathlib import Path
from typing import Final

logger = logging.getLogger(__name__)

_KEY_TYPES: Final[tuple[str, ...]] = (
    "ssh-ed25519",
    "ssh-rsa",
    "ecdsa-sha2-nistp256",
    "ecdsa-sha2-nistp384",
    "ecdsa-sha2-nistp521",
    "sk-ssh-ed25519@openssh.com",
    "sk-ecdsa-sha2-nistp256@openssh.com",
)
_MAX_BYTES: Final[int] = 16 * 1024


class SshPubkeyError(RuntimeError):
    """The SSH public key for the pod is missing or invalid; ``up()`` must not create a pod."""


def pubkey_path(ssh_key_path: Path) -> Path:
    """``<ssh_key_path>.pub`` (e.g. ~/.ssh/runpod_witchcraft -> ~/.ssh/runpod_witchcraft.pub)."""
    base = ssh_key_path.expanduser()
    return base.with_name(base.name + ".pub")


def load_ssh_pubkey(ssh_key_path: Path) -> str:
    """Return the single public-key line from ``<ssh_key_path>.pub`` or raise ``SshPubkeyError``.

    Never echoes key material in an error and logs only the key type.
    """
    path = pubkey_path(ssh_key_path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise SshPubkeyError(
            f"SSH public key not found/readable at {path} ({type(exc).__name__}); a pod without "
            "it would have no sshd and bill while unreachable. Create it with "
            f"`ssh-keygen -y -f {ssh_key_path} > {path}`"
        ) from exc
    if len(raw) > _MAX_BYTES:
        raise SshPubkeyError(f"{path} is too large to be a public key")
    text = raw.decode("utf-8", errors="replace")
    if "PRIVATE KEY" in text.upper():
        raise SshPubkeyError(
            f"{path} contains private-key material; refusing to send it to a pod. It must hold "
            "only the single public-key line"
        )
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise SshPubkeyError(f"{path} must contain exactly one public-key line, found {len(lines)}")
    parts = lines[0].split()
    if len(parts) < 2 or parts[0] not in _KEY_TYPES:
        raise SshPubkeyError(f"{path} does not look like an SSH public key (type not recognised)")
    try:
        blob = base64.b64decode(parts[1], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise SshPubkeyError(f"{path}: key body is not valid base64") from exc
    if not blob.startswith(len(parts[0]).to_bytes(4, "big") + parts[0].encode("ascii")):
        raise SshPubkeyError(f"{path}: key body does not match its declared type {parts[0]!r}")
    logger.info("loaded SSH public key (%s) from %s", parts[0], path)
    return lines[0]
