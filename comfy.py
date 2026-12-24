"""Client for a local ComfyUI server: process start, REST calls, progress events."""

import asyncio
import json
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parent
COMFY_DIR = ROOT / "ComfyUI"
OUTPUT_DIR = COMFY_DIR / "output"
MODELS_DIR = COMFY_DIR / "models"
SAVE_NODE = "9"
# ComfyUI does not see VRAM used by Windows and other programs. Without this
# margin a 12 GB card overflows into shared memory with Flux (measured on an
# Arc B580: 478 s per step without it, 1.8 s per step with it).
RESERVED_VRAM_GB = 3
CHECKPOINT_VAE = "From checkpoint"
NO_LORA = "None"


class ComfyError(Exception):
    pass


def is_up(base_url):
    try:
        with urllib.request.urlopen(f"{base_url}/api/system_stats", timeout=2):
            return True
    except OSError:
        return False


def start_server(port, log_path):
    """Starts ComfyUI without a console window, logging to log_path."""
    command = [sys.executable.replace("pythonw.exe", "python.exe"), "main.py", "--listen", "127.0.0.1", "--port", str(port), "--reserve-vram", str(RESERVED_VRAM_GB)]
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(command, cwd=COMFY_DIR, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)


def request(base_url, route, body=None, raw=False):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} if data else {}
    call = urllib.request.Request(f"{base_url}/api/{route}", data=data, headers=headers)
    try:
        with urllib.request.urlopen(call, timeout=60) as response:
            payload = response.read()
    except urllib.error.HTTPError as error:
        raise ComfyError(describe_error(error.read())) from error
    except OSError as error:
        raise ComfyError(f"ComfyUI is not reachable: {error}") from error
    if raw:
        return payload
    return json.loads(payload) if payload else {}


def describe_error(payload):
    try:
        data = json.loads(payload)
    except ValueError:
        return payload.decode(errors="replace")[:500] or "Request failed"
    error = data.get("error")
    lines = [error.get("message", "Request failed") if isinstance(error, dict) else str(error or "Request failed")]
    for node in (data.get("node_errors") or {}).values():
        for item in node.get("errors", []):
            lines.append(f"{node.get('class_type')}: {item.get('message')} {item.get('details', '')}".strip())
    return "\n".join(lines)


def combo_options(spec):
    return spec[0] if isinstance(spec[0], list) else spec[1].get("options", [])


def node_inputs(base_url, node):
    return request(base_url, f"object_info/{node}")[node]["input"]["required"]


def list_options(base_url):
    """Returns the checkpoints, LoRAs, VAEs, samplers and schedulers ComfyUI offers."""
    sampler = node_inputs(base_url, "KSampler")
    vaes = combo_options(node_inputs(base_url, "VAELoader")["vae_name"])
    return {
        "models": combo_options(node_inputs(base_url, "CheckpointLoaderSimple")["ckpt_name"]),
        "loras": combo_options(node_inputs(base_url, "LoraLoader")["lora_name"]),
        # ComfyUI also lists built-in pseudo entries such as "pixel_space".
        "vaes": [name for name in vaes if "." in name],
        "samplers": combo_options(sampler["sampler_name"]),
        "schedulers": combo_options(sampler["scheduler"]),
    }


def build_workflow(settings):
    """Checkpoint -> LoRAs -> clip skip -> prompts -> sampler -> VAE decode -> save.

    With settings["flux"], the prompt strength comes from a FluxGuidance node,
    CFG is fixed at 1 and clip skip does not apply.
    """
    flux = settings.get("flux", False)
    model, clip, vae = ["4", 0], ["4", 1], ["4", 2]
    positive = ["6", 0]
    extra = {}
    for index, lora in enumerate(settings.get("loras", [])):
        if lora["name"] == NO_LORA or not lora["strength"]:
            continue
        node = f"lora{index}"
        extra[node] = {
            "class_type": "LoraLoader",
            "inputs": {"lora_name": lora["name"], "strength_model": lora["strength"], "strength_clip": lora["strength"], "model": model, "clip": clip},
        }
        model, clip = [node, 0], [node, 1]
    if flux:
        extra["guidance"] = {"class_type": "FluxGuidance", "inputs": {"conditioning": positive, "guidance": settings["guidance"]}}
        positive = ["guidance", 0]
    elif settings.get("clip_skip", 1) > 1:
        extra["clipskip"] = {"class_type": "CLIPSetLastLayer", "inputs": {"stop_at_clip_layer": -settings["clip_skip"], "clip": clip}}
        clip = ["clipskip", 0]
    if settings.get("vae", CHECKPOINT_VAE) != CHECKPOINT_VAE:
        extra["vae"] = {"class_type": "VAELoader", "inputs": {"vae_name": settings["vae"]}}
        vae = ["vae", 0]
    return {
        **extra,
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": settings["model"]}},
        "5": {
            "class_type": "EmptySD3LatentImage" if flux else "EmptyLatentImage",
            "inputs": {"width": settings["width"], "height": settings["height"], "batch_size": settings["batch"]},
        },
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": settings["prompt"], "clip": clip}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": settings["negative"], "clip": clip}},
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": settings["seed"],
                "steps": settings["steps"],
                "cfg": 1.0 if flux else settings["cfg"],
                "sampler_name": settings["sampler"],
                "scheduler": settings["scheduler"],
                "denoise": 1,
                "model": model,
                "positive": positive,
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": vae}},
        SAVE_NODE: {"class_type": "SaveImage", "inputs": {"filename_prefix": "arcgen", "images": ["8", 0]}},
    }


def submit(base_url, settings, client_id):
    return request(base_url, "prompt", {"prompt": build_workflow(settings), "client_id": client_id})["prompt_id"]


def poll_result(base_url, prompt_id):
    """Returns None while running, else the list of saved image descriptors."""
    entry = request(base_url, f"history/{prompt_id}").get(prompt_id)
    if not entry:
        return None
    status = entry.get("status", {})
    if status.get("status_str") == "error":
        messages = dict((kind, data) for kind, data in status.get("messages", []))
        if "execution_interrupted" in messages:
            raise ComfyError("Cancelled.")
        raise ComfyError(messages.get("execution_error", {}).get("exception_message", "Generation failed."))
    return entry.get("outputs", {}).get(SAVE_NODE, {}).get("images", [])


def fetch_image(base_url, image):
    query = urllib.parse.urlencode({"filename": image["filename"], "subfolder": image["subfolder"], "type": image["type"]})
    return request(base_url, f"view?{query}", raw=True)


def interrupt(base_url):
    request(base_url, "interrupt", {})


def listen_progress(base_url, client_id, on_progress, stop_event):
    """Blocks, calling on_progress(step, total) for every sampler step."""

    async def listen():
        url = base_url.replace("http", "ws", 1) + f"/ws?clientId={client_id}"
        async with aiohttp.ClientSession() as session:
            while not stop_event.is_set():
                try:
                    async with session.ws_connect(url, heartbeat=20) as socket:
                        while not stop_event.is_set():
                            try:
                                message = await socket.receive(timeout=1)
                            except asyncio.TimeoutError:
                                continue
                            if message.type != aiohttp.WSMsgType.TEXT:
                                if message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                    break
                                continue
                            event = json.loads(message.data)
                            if event.get("type") == "progress":
                                on_progress(event["data"]["value"], event["data"]["max"])
                except (aiohttp.ClientError, OSError):
                    pass
                await asyncio.sleep(1)

    asyncio.run(listen())
