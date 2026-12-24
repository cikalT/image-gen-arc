"""Tells which base model a .safetensors file belongs to by reading its header.

Only the JSON header at the start of the file is read (tensor names, shapes
and metadata), never the weights, so this is fast even for 7 GB checkpoints.
Run `python model_info.py` to list every checkpoint and LoRA with its family.
"""

import functools
import json
import struct
from pathlib import Path

SD15 = "SD 1.5"
SD2 = "SD 2.x"
SDXL = "SDXL"
SD3 = "SD 3"
FLUX = "Flux"
FLUX_PARTIAL = "Flux (diffusion model only)"
SUPPORTED_FAMILIES = (SD15, SD2, SDXL, FLUX)
NATIVE_SIDE = {SD15: 512, SD2: 768, SDXL: 1024, FLUX: 1024}
UNSUPPORTED_HINT = {
    FLUX_PARTIAL: "It has no text encoders or VAE inside. Use an all-in-one Flux checkpoint such as flux1-dev-fp8.safetensors.",
    SD3: "Pick an SD 1.5, SDXL-based or all-in-one Flux checkpoint.",
}

MAX_HEADER_BYTES = 100 * 1024 * 1024
# First match wins; SDXL is listed before SD 1.5 because both carry a CLIP-L encoder.
CHECKPOINT_MARKERS = (
    ("model.diffusion_model.double_blocks.", FLUX),
    ("double_blocks.", FLUX_PARTIAL),
    ("model.diffusion_model.joint_blocks.", SD3),
    ("conditioner.embedders.1.", SDXL),
    ("cond_stage_model.model.", SD2),
    ("cond_stage_model.transformer.", SD15),
)
# Width of the text conditioning a cross-attention LoRA layer is trained for.
CONTEXT_WIDTH_FAMILY = {768: SD15, 1024: SD2, 2048: SDXL}
METADATA_FAMILY = (("sdxl", SDXL), ("stable-diffusion-xl", SDXL), ("sd_v1", SD15), ("stable-diffusion-v1", SD15), ("sd_v2", SD2), ("flux", FLUX))


@functools.lru_cache(maxsize=256)
def _read_header(path, modified):
    try:
        with open(path, "rb") as file:
            (length,) = struct.unpack("<Q", file.read(8))
            if length > MAX_HEADER_BYTES:
                return None
            return json.loads(file.read(length))
    except (OSError, ValueError, struct.error):
        return None


def read_header(path):
    """Returns the safetensors header dict, or None for other or unreadable files."""
    path = Path(path)
    if path.suffix.lower() not in (".safetensors", ".sft") or not path.is_file():
        return None
    return _read_header(str(path), path.stat().st_mtime)


def checkpoint_family(path):
    header = read_header(path)
    if not header:
        return None
    for marker, family in CHECKPOINT_MARKERS:
        if any(key.startswith(marker) for key in header):
            # A Flux file is only a full checkpoint when the text encoders are inside.
            if family == FLUX and not any(key.startswith("text_encoders.") for key in header):
                return FLUX_PARTIAL
            return family
    return None


def is_v_prediction(path):
    header = read_header(path)
    return bool(header) and "v_pred" in header


def lora_family(path):
    header = read_header(path)
    if not header:
        return None
    # Flux block names, in both the original and the diffusers naming.
    if any(name in key for key in header for name in ("double_blocks", "single_blocks", "single_transformer_blocks")):
        return FLUX
    for key, tensor in header.items():
        # Covers kohya (attn2_to_k.lora_down) and diffusers (attn2.to_k.lora_A) names.
        if "attn2" in key and "to_k" in key and ("lora_down" in key or "lora_A" in key):
            family = CONTEXT_WIDTH_FAMILY.get(tensor.get("shape", [0, 0])[-1] if len(tensor.get("shape", [])) == 2 else 0)
            if family:
                return family
    if any(key.startswith(("lora_te2_", "lora_unet_input_blocks_")) for key in header):
        return SDXL
    metadata = header.get("__metadata__") or {}
    declared = " ".join(str(metadata.get(name, "")) for name in ("ss_base_model_version", "modelspec.architecture")).lower()
    for marker, family in METADATA_FAMILY:
        if marker in declared:
            return family
    return None


if __name__ == "__main__":
    models = Path(__file__).resolve().parent / "ComfyUI" / "models"
    for folder, detect in (("checkpoints", checkpoint_family), ("loras", lora_family)):
        print(folder)
        for file in sorted((models / folder).rglob("*.safetensors")):
            note = "  (v-prediction)" if folder == "checkpoints" and is_v_prediction(file) else ""
            print(f"  {detect(file) or 'unknown':8} {file.name}{note}")
