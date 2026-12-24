"""Arc Image Generator: a desktop UI for ComfyUI text-to-image on Intel Arc.

    .venv\\Scripts\\python.exe app.py

Starts ComfyUI in the background (unless one is already listening), shows
live hardware readings and drives a text-to-image workflow.
"""

import io
import json
import os
import queue
import random
import re
import threading
import time
import uuid

import customtkinter as ctk
from PIL import Image

import comfy
import model_info
import monitor
from help_window import HelpWindow

COMFY_PORT = 8188
BASE_URL = f"http://127.0.0.1:{COMFY_PORT}"
SETTINGS_PATH = comfy.ROOT / "settings.json"
LOG_PATH = comfy.ROOT / "comfyui.log"

SIZE_PRESETS = {
    "512 × 512 (SD 1.5 square)": (512, 512),
    "512 × 768 (SD 1.5 portrait)": (512, 768),
    "768 × 512 (SD 1.5 landscape)": (768, 512),
    "1024 × 1024 (SDXL, Flux square)": (1024, 1024),
    "832 × 1216 (SDXL, Flux portrait)": (832, 1216),
    "1216 × 832 (SDXL, Flux landscape)": (1216, 832),
}
CUSTOM_SIZE = "Custom"
LORA_SLOTS = 3
LORA_STRENGTH_RANGE = (-4, 4)
DEFAULTS = {
    "model": "",
    "prompt": "",
    "negative": "blurry, low quality, watermark, text",
    "width": 512,
    "height": 512,
    "steps": 25,
    "cfg": 7.0,
    "guidance": 3.5,
    "sampler": "euler_ancestral",
    "scheduler": "normal",
    "seed": 42,
    "batch": 1,
    "random_seed": True,
    "vae": comfy.CHECKPOINT_VAE,
    "clip_skip": 1,
    "loras": [{"name": comfy.NO_LORA, "strength": 1.0}] * LORA_SLOTS,
    "help_language": "en",
}
NUMBER_FIELDS = {
    "width": (int, 256, 2048),
    "height": (int, 256, 2048),
    "steps": (int, 1, 150),
    "cfg": (float, 1, 30),
    "guidance": (float, 0, 20),
    "seed": (int, 0, 2**32 - 1),
    "batch": (int, 1, 8),
    "clip_skip": (int, 1, 12),
}

MUTED = ("gray40", "gray65")
LEVEL_COLORS = {"ok": ("#2f7fd6", "#4c9aff"), "warn": ("#c77700", "#f5a524"), "danger": ("#c62828", "#ff6b6b")}
GPU_TEMP_LIMITS = (80, 90)
VRAM_LIMITS = (95, 99)
RAM_LIMITS = (85, 95)
THUMBNAIL = 84
STATUS_RESERVED_WIDTH = 290  # the two buttons beside the status line plus padding
GIB = 2**30
FLUX_SAMPLER, FLUX_SCHEDULER, FLUX_STEPS = "euler", "simple", 20
EMBEDDING_PATTERN = re.compile(r"embedding:([^\s,():]+)", re.IGNORECASE)


def open_folder(path):
    path.mkdir(parents=True, exist_ok=True)
    os.startfile(path)


def level_for(value, limits):
    if value >= limits[1]:
        return "danger"
    return "warn" if value >= limits[0] else "ok"


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Arc Image Generator")
        self.geometry("1240x860")
        self.minsize(980, 640)

        self.events = queue.Queue()
        self.stop_event = threading.Event()
        self.client_id = uuid.uuid4().hex
        self.server = None
        self.running = False
        self.started_at = 0.0
        self.step_text = ""
        self.pictures = []
        self.current = None
        self.help_window = None
        self.before_flux = None
        self.settings = {**DEFAULTS, **self.load_settings()}

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.build_monitor()
        self.build_form()
        self.build_output()
        self.set_ready(False)

        threading.Thread(target=self.run_monitor, daemon=True).start()
        threading.Thread(target=self.run_backend, daemon=True).start()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(100, self.drain_events)

    # ----- layout -----

    def build_monitor(self):
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=12, pady=(12, 0))
        self.tiles = {}
        for column, (key, title) in enumerate(
            [("gpu_load", "GPU load"), ("gpu_temp", "GPU temperature"), ("vram", "VRAM"), ("cpu", "CPU load"), ("ram", "RAM")]
        ):
            bar.grid_columnconfigure(column, weight=1, uniform="tile")
            tile = ctk.CTkFrame(bar)
            tile.grid(row=0, column=column, sticky="ew", padx=4)
            ctk.CTkLabel(tile, text=title, text_color=MUTED, font=ctk.CTkFont(size=12), anchor="w").pack(fill="x", padx=12, pady=(8, 0))
            value = ctk.CTkLabel(tile, text="–", font=ctk.CTkFont(size=20, weight="bold"), anchor="w")
            value.pack(fill="x", padx=12)
            progress = ctk.CTkProgressBar(tile, height=6)
            progress.set(0)
            progress.pack(fill="x", padx=12, pady=(2, 4))
            detail = ctk.CTkLabel(tile, text="", text_color=MUTED, font=ctk.CTkFont(size=11), anchor="w")
            detail.pack(fill="x", padx=12, pady=(0, 6))
            self.tiles[key] = (value, progress, detail)

    def build_form(self):
        side = ctk.CTkFrame(self, fg_color="transparent")
        side.grid(row=1, column=0, sticky="ns", padx=(16, 8), pady=12)
        side.grid_rowconfigure(0, weight=1)
        form = ctk.CTkScrollableFrame(side, width=360)
        form.grid(row=0, column=0, sticky="nsew")
        form.grid_columnconfigure((0, 1), weight=1, uniform="field")
        self.variables = {name: ctk.StringVar(value=str(self.settings[name])) for name in NUMBER_FIELDS}
        self.random_seed = ctk.BooleanVar(value=self.settings["random_seed"])
        row = iter(range(100))

        def small_button(parent, text, command):
            return ctk.CTkButton(parent, text=text, height=22, width=10, font=ctk.CTkFont(size=11), fg_color="transparent", border_width=1, text_color=("gray10", "gray90"), command=command)

        def label(text, label_row=None, column=0, span=2, folder=None, folder_text="Open folder"):
            """A field caption; with folder, a button opening that models subfolder."""
            line = ctk.CTkFrame(form, fg_color="transparent")
            line.grid(row=next(row) if label_row is None else label_row, column=column, columnspan=span, sticky="ew", padx=6, pady=(8, 2))
            line.caption = ctk.CTkLabel(line, text=text, anchor="w", height=22, font=ctk.CTkFont(size=12, weight="bold"))
            line.caption.pack(side="left")
            if folder:
                small_button(line, folder_text, lambda: open_folder(comfy.MODELS_DIR / folder)).pack(side="right")
            return line

        def pair(left_text, left_widget, right_text, right_widget, left_folder=None):
            labels_row = next(row)
            label(left_text, labels_row, 0, 1, folder=left_folder)
            right_line = label(right_text, labels_row, 1, 1)
            widgets_row = next(row)
            left_widget.grid(row=widgets_row, column=0, sticky="ew", padx=6)
            right_widget.grid(row=widgets_row, column=1, sticky="ew", padx=6)
            return right_line.caption

        def entry(name):
            return ctk.CTkEntry(form, textvariable=self.variables[name])

        def menu(command=None):
            return ctk.CTkOptionMenu(form, values=["…"], command=command, dynamic_resizing=False)

        model_line = label("Model", folder="checkpoints")
        self.refresh_button = small_button(model_line, "Refresh lists", self.refresh_models)
        self.refresh_button.pack(side="right", padx=(0, 6))
        self.model_menu = menu(self.on_model_change)
        self.model_menu.grid(row=next(row), column=0, columnspan=2, sticky="ew", padx=6)
        self.family_label = ctk.CTkLabel(form, text="", text_color=MUTED, font=ctk.CTkFont(size=11), anchor="w", height=18)
        self.family_label.grid(row=next(row), column=0, columnspan=2, sticky="ew", padx=8)

        label("LoRA and strength", folder="loras")
        self.lora_hint = ctk.CTkLabel(form, text="Optional. Up to 3 can be combined.", text_color=MUTED, font=ctk.CTkFont(size=11), anchor="w", height=18)
        self.lora_hint.grid(row=next(row), column=0, columnspan=2, sticky="ew", padx=8, pady=(0, 2))
        self.all_loras = []
        self.saved_loras_applied = False
        self.lora_menus, self.lora_strengths = [], []
        for slot in self.settings["loras"]:
            line = ctk.CTkFrame(form, fg_color="transparent")
            line.grid(row=next(row), column=0, columnspan=2, sticky="ew", padx=6, pady=(0, 4))
            line.grid_columnconfigure(0, weight=1)
            lora_menu = ctk.CTkOptionMenu(line, values=[comfy.NO_LORA], dynamic_resizing=False)
            lora_menu.grid(row=0, column=0, sticky="ew")
            strength = ctk.StringVar(value=f"{slot['strength']:g}")
            ctk.CTkEntry(line, textvariable=strength, width=64).grid(row=0, column=1, padx=(8, 0))
            self.lora_menus.append(lora_menu)
            self.lora_strengths.append(strength)

        label("Prompt", folder="embeddings", folder_text="Open embeddings folder")
        self.prompt_box = ctk.CTkTextbox(form, height=110, wrap="word")
        self.prompt_box.grid(row=next(row), column=0, columnspan=2, sticky="ew", padx=6)
        self.prompt_box.insert("1.0", self.settings["prompt"])
        self.negative_caption = label("Negative prompt").caption
        self.negative_box = ctk.CTkTextbox(form, height=64, wrap="word")
        self.negative_box.grid(row=next(row), column=0, columnspan=2, sticky="ew", padx=6)
        self.negative_box.insert("1.0", self.settings["negative"])

        label("Size")
        self.size_menu = ctk.CTkOptionMenu(form, values=[*SIZE_PRESETS, CUSTOM_SIZE], command=self.on_size_change, dynamic_resizing=False)
        self.size_menu.grid(row=next(row), column=0, columnspan=2, sticky="ew", padx=6)
        pair("Width", entry("width"), "Height", entry("height"))
        self.strength_entry = entry("cfg")
        self.strength_caption = pair("Steps", entry("steps"), "CFG scale", self.strength_entry)
        self.sampler_menu, self.scheduler_menu = menu(), menu()
        pair("Sampler", self.sampler_menu, "Scheduler", self.scheduler_menu)
        self.vae_menu = menu()
        self.clip_skip_caption = pair("VAE", self.vae_menu, "Clip skip", entry("clip_skip"), left_folder="vae")
        self.seed_entry = entry("seed")
        pair("Seed", self.seed_entry, "Images", entry("batch"))
        ctk.CTkCheckBox(form, text="New random seed for every run", variable=self.random_seed, command=self.sync_seed_state).grid(
            row=next(row), column=0, columnspan=2, sticky="w", padx=6, pady=12
        )

        actions = ctk.CTkFrame(side, fg_color="transparent")
        actions.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        actions.grid_columnconfigure((0, 1), weight=1, uniform="action")
        self.generate_button = ctk.CTkButton(actions, text="Generate", height=38, font=ctk.CTkFont(size=14, weight="bold"), command=self.generate)
        self.generate_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.cancel_button = ctk.CTkButton(actions, text="Cancel", height=38, fg_color="transparent", border_width=1, text_color=("gray10", "gray90"), state="disabled", command=self.cancel)
        self.cancel_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        for name in ("width", "height"):
            self.variables[name].trace_add("write", lambda *_: self.sync_size_menu())
        self.sync_size_menu()
        self.sync_seed_state()

    def build_output(self):
        output = ctk.CTkFrame(self)
        output.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=12)
        output.grid_columnconfigure(0, weight=1)
        output.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(output, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 4))
        header.grid_columnconfigure(0, weight=1)
        self.status_label = ctk.CTkLabel(header, text="Starting ComfyUI…", anchor="w", justify="left", wraplength=640)
        self.status_label.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(header, text="Open output folder", width=140, height=26, fg_color="transparent", border_width=1, text_color=("gray10", "gray90"), command=lambda: open_folder(comfy.OUTPUT_DIR)).grid(row=0, column=1, padx=(8, 0))
        ctk.CTkButton(header, text="Help", width=70, height=26, command=self.open_help).grid(row=0, column=2, padx=(8, 0))
        self.progress = ctk.CTkProgressBar(output, height=8)
        self.progress.set(0)
        self.progress.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 8))

        self.preview = ctk.CTkLabel(output, text="Generated images appear here.", text_color=MUTED)
        self.preview.grid(row=2, column=0, sticky="nsew", padx=14)
        self.preview.bind("<Configure>", lambda _: self.fit_preview())
        self.caption = ctk.CTkLabel(output, text="", text_color=MUTED, font=ctk.CTkFont(size=12), wraplength=640)
        self.caption.grid(row=3, column=0, sticky="ew", padx=14, pady=(6, 0))
        self.strip = ctk.CTkScrollableFrame(output, orientation="horizontal", height=THUMBNAIL + 12, fg_color="transparent")
        # Driven by the panel width, which does not depend on the labels themselves.
        output.bind("<Configure>", lambda event: self.fit_text(event.width))

    # ----- settings -----

    def load_settings(self):
        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        settings = {key: value for key, value in saved.items() if key in DEFAULTS}
        loras = [slot for slot in settings.get("loras", []) if isinstance(slot, dict) and {"name", "strength"} <= slot.keys()]
        settings["loras"] = (loras + DEFAULTS["loras"])[:LORA_SLOTS]
        return settings

    def collect_settings(self, require_prompt=True):
        """Returns the validated form values, raising ValueError with a message."""
        settings = {
            "model": self.model_menu.get(),
            "prompt": self.prompt_box.get("1.0", "end").strip(),
            "negative": self.negative_box.get("1.0", "end").strip(),
            "sampler": self.sampler_menu.get(),
            "scheduler": self.scheduler_menu.get(),
            "random_seed": self.random_seed.get(),
            "vae": self.vae_menu.get(),
            "loras": [],
            "help_language": self.settings["help_language"],
        }

        def number(title, text, kind, low, high):
            try:
                value = kind(text)
            except ValueError:
                raise ValueError(f"{title} must be a number.") from None
            if not low <= value <= high:
                raise ValueError(f"{title} must be between {low} and {high}.")
            return value

        for name, (kind, low, high) in NUMBER_FIELDS.items():
            settings[name] = number(name.replace("_", " ").capitalize(), self.variables[name].get(), kind, low, high)
        for index, (lora_menu, strength) in enumerate(zip(self.lora_menus, self.lora_strengths), start=1):
            settings["loras"].append({"name": lora_menu.get(), "strength": number(f"LoRA {index} strength", strength.get(), float, *LORA_STRENGTH_RANGE)})
        if require_prompt and not settings["prompt"]:
            raise ValueError("Write a prompt first.")
        return settings

    def save_settings(self):
        try:
            SETTINGS_PATH.write_text(json.dumps(self.collect_settings(require_prompt=False), indent=2), encoding="utf-8")
        except (OSError, ValueError):
            pass

    def sync_size_menu(self):
        size = (self.variables["width"].get(), self.variables["height"].get())
        match = next((name for name, (w, h) in SIZE_PRESETS.items() if (str(w), str(h)) == size), CUSTOM_SIZE)
        self.size_menu.set(match)

    def sync_seed_state(self):
        self.seed_entry.configure(state="disabled" if self.random_seed.get() else "normal")

    def on_size_change(self, name):
        if name in SIZE_PRESETS:
            width, height = SIZE_PRESETS[name]
            self.variables["width"].set(str(width))
            self.variables["height"].set(str(height))

    def model_family(self):
        return model_info.checkpoint_family(comfy.MODELS_DIR / "checkpoints" / self.model_menu.get())

    def show_model_family(self):
        family = self.model_family()
        if family is None:
            self.family_label.configure(text="Base model: unknown", text_color=MUTED)
        elif family not in model_info.SUPPORTED_FAMILIES:
            self.family_label.configure(text=f"Base model: {family}, not supported by this app", text_color=LEVEL_COLORS["danger"])
        else:
            v_prediction = model_info.is_v_prediction(comfy.MODELS_DIR / "checkpoints" / self.model_menu.get())
            self.family_label.configure(text=f"Base model: {family}" + (" · v-prediction" if v_prediction else ""), text_color=MUTED)
        # Flux has no CFG, negative prompt or clip skip; its prompt strength is "guidance".
        flux = family == model_info.FLUX
        self.strength_caption.configure(text="Guidance (Flux)" if flux else "CFG scale")
        self.strength_entry.configure(textvariable=self.variables["guidance" if flux else "cfg"])
        self.negative_caption.configure(text="Negative prompt (not used by Flux)" if flux else "Negative prompt")
        self.clip_skip_caption.configure(text="Clip skip (not used)" if flux else "Clip skip")

    def update_lora_menus(self, saved=None):
        """Lists only LoRAs that fit the selected model; returns the selections it had to clear."""
        family = self.model_family()
        if family:
            fitting = [name for name in self.all_loras if model_info.lora_family(comfy.MODELS_DIR / "loras" / name) in (None, family)]
        else:
            fitting = list(self.all_loras)
        values = [comfy.NO_LORA, *fitting]
        cleared = []
        for index, lora_menu in enumerate(self.lora_menus):
            wanted = saved[index] if saved else lora_menu.get()
            lora_menu.configure(values=values)
            lora_menu.set(wanted if wanted in values else comfy.NO_LORA)
            if wanted in self.all_loras and wanted not in values:
                cleared.append(wanted)
        hint = "Optional. Up to 3 can be combined."
        if family and self.all_loras:
            hint += f" Showing {len(fitting)} of {len(self.all_loras)}: those for {family}."
        self.lora_hint.configure(text=hint)
        return cleared

    def on_model_change(self, name):
        self.show_model_family()
        family = self.model_family()
        notes = []
        cleared = self.update_lora_menus()
        if cleared:
            notes.append(f"Removed {', '.join(cleared)} from the LoRA slots: not made for {family} models.")
        # Files without a readable header fall back to the name.
        side = model_info.NATIVE_SIDE.get(family) or (1024 if "xl" in name.lower() else 512)
        self.variables["width"].set(str(side))
        self.variables["height"].set(str(side))
        if family == model_info.FLUX and self.before_flux is None:
            self.before_flux = (self.sampler_menu.get(), self.scheduler_menu.get(), self.variables["steps"].get())
            if FLUX_SAMPLER in self.sampler_menu.cget("values") and FLUX_SCHEDULER in self.scheduler_menu.cget("values"):
                self.sampler_menu.set(FLUX_SAMPLER)
                self.scheduler_menu.set(FLUX_SCHEDULER)
            self.variables["steps"].set(str(FLUX_STEPS))
            notes.append(f"Flux model: sampler set to {FLUX_SAMPLER} / {FLUX_SCHEDULER} and {FLUX_STEPS} steps. Guidance replaces CFG scale.")
        elif family != model_info.FLUX and self.before_flux:
            sampler, scheduler, steps = self.before_flux
            self.before_flux = None
            self.sampler_menu.set(sampler)
            self.scheduler_menu.set(scheduler)
            self.variables["steps"].set(steps)
            notes.append(f"Sampler, scheduler and steps are back to {sampler} / {scheduler}, {steps} steps.")
        if notes:
            self.set_status(" ".join(notes))

    def check_compatibility(self, settings):
        """Raises ValueError when the model or a LoRA cannot work together."""
        family = self.model_family()
        if family and family not in model_info.SUPPORTED_FAMILIES:
            hint = model_info.UNSUPPORTED_HINT.get(family, "Pick an SD 1.5, SDXL-based or all-in-one Flux checkpoint.")
            raise ValueError(f"{settings['model']} is a {family} file, which this app cannot run. {hint}")
        for lora in settings["loras"]:
            if lora["name"] == comfy.NO_LORA or not lora["strength"]:
                continue
            lora_family = model_info.lora_family(comfy.MODELS_DIR / "loras" / lora["name"])
            if family and lora_family and lora_family != family:
                raise ValueError(f"{lora['name']} is a LoRA for {lora_family}, but the selected model is {family}. Set that slot to None or pick a matching LoRA.")
        embeddings = comfy.MODELS_DIR / "embeddings"
        available = {name.lower() for file in embeddings.rglob("*.*") for name in (file.name, file.stem)}
        for name in EMBEDDING_PATTERN.findall(settings["prompt"] + " " + settings["negative"]):
            if name.lower() not in available:
                raise ValueError(f"Embedding \"{name}\" was not found in ComfyUI\\models\\embeddings. Check the spelling or remove it from the prompt.")

    def apply_options(self, options):
        for widget, values, saved in (
            (self.model_menu, options["models"], self.settings["model"]),
            (self.sampler_menu, options["samplers"], self.settings["sampler"]),
            (self.scheduler_menu, options["schedulers"], self.settings["scheduler"]),
            (self.vae_menu, [comfy.CHECKPOINT_VAE, *options["vaes"]], self.settings["vae"]),
        ):
            current = widget.get()
            wanted = current if current in values else saved
            widget.configure(values=values or ["–"])
            widget.set(wanted if wanted in values else (values[0] if values else "–"))
        if not options["models"]:
            self.set_status("No checkpoints found. Press Open folder next to Model, put .safetensors files there, then press Refresh lists.", error=True)
            self.set_ready(False)
            self.refresh_button.configure(state="normal")
            return
        self.show_model_family()
        self.all_loras = options["loras"]
        # Saved slots are restored once; later refreshes keep what is selected.
        saved = None if self.saved_loras_applied else [slot["name"] for slot in self.settings["loras"]]
        self.saved_loras_applied = True
        cleared = self.update_lora_menus(saved)
        self.set_ready(True)
        status = f"Ready · {len(options['models'])} model(s), {len(options['loras'])} LoRA(s), {len(options['vaes'])} VAE(s) available."
        if cleared:
            status += f" Removed {', '.join(cleared)} from the LoRA slots: not made for {self.model_family()} models."
        self.set_status(status)

    # ----- state -----

    def set_status(self, text, error=False):
        self.status_label.configure(text=text, text_color=LEVEL_COLORS["danger"] if error else ("gray10", "gray90"))

    def set_ready(self, ready):
        self.generate_button.configure(state="normal" if ready and not self.running else "disabled")
        self.refresh_button.configure(state="normal" if ready and not self.running else "disabled")

    def set_running(self, running):
        self.running = running
        self.cancel_button.configure(state="normal" if running else "disabled")
        self.set_ready(True)

    def update_tile(self, key, fraction, value, detail="", level="ok"):
        value_label, progress, detail_label = self.tiles[key]
        value_label.configure(text=value, text_color=LEVEL_COLORS[level] if level != "ok" else ("gray10", "gray95"))
        progress.configure(progress_color=LEVEL_COLORS[level])
        progress.set(max(0, min(1, fraction)))
        detail_label.configure(text=detail)

    def show_reading(self, reading):
        name = (reading["gpu_name"] or "GPU").replace("(R)", "").replace("(TM)", "").replace(" Graphics", "")
        if reading["gpu_load"] is None:
            self.update_tile("gpu_load", 0, "n/a", name)
        else:
            self.update_tile("gpu_load", reading["gpu_load"] / 100, f"{reading['gpu_load']:.0f} %", name)
        if reading["gpu_temp"] is None:
            self.update_tile("gpu_temp", 0, "n/a", "sensor not available")
        else:
            level = level_for(reading["gpu_temp"], GPU_TEMP_LIMITS)
            note = {"ok": "normal", "warn": "running hot", "danger": "too hot, pause generating"}[level]
            self.update_tile("gpu_temp", reading["gpu_temp"] / 100, f"{reading['gpu_temp']:.0f} °C", note, level)
        if reading["vram_total"]:
            percent = 100 * reading["vram_used"] / reading["vram_total"]
            self.update_tile("vram", percent / 100, f"{reading['vram_used'] / GIB:.1f} / {reading['vram_total'] / GIB:.1f} GB", f"{percent:.0f} % used", level_for(percent, VRAM_LIMITS))
        else:
            self.update_tile("vram", 0, "n/a", "sensor not available")
        self.update_tile("cpu", reading["cpu_load"] / 100, f"{reading['cpu_load']:.0f} %", f"{reading['cpu_threads']} threads · temperature n/a")
        percent = 100 * reading["ram_used"] / reading["ram_total"]
        self.update_tile("ram", percent / 100, f"{reading['ram_used'] / GIB:.1f} / {reading['ram_total'] / GIB:.1f} GB", f"{percent:.0f} % used", level_for(percent, RAM_LIMITS))

    # ----- images -----

    def add_pictures(self, pictures, caption):
        first_new = len(self.pictures)
        self.strip.grid(row=4, column=0, sticky="ew", padx=8, pady=(4, 8))
        for picture, filename in pictures:
            index = len(self.pictures)
            self.pictures.append((picture, f"{filename} · {caption}"))
            thumbnail = ctk.CTkImage(picture, size=(THUMBNAIL, round(THUMBNAIL * picture.height / picture.width)) if picture.width >= picture.height else (round(THUMBNAIL * picture.width / picture.height), THUMBNAIL))
            button = ctk.CTkButton(self.strip, text="", image=thumbnail, width=THUMBNAIL + 8, height=THUMBNAIL + 8, fg_color="transparent", command=lambda i=index: self.show_picture(i))
            before = self.strip.winfo_children()
            button.pack(side="left", padx=2, before=before[0] if len(before) > 1 else None)
        self.show_picture(first_new)

    def fit_text(self, panel_width):
        """Wraps the status and caption at the panel's real width so long lines are not clipped."""
        width = int(panel_width / ctk.ScalingTracker.get_window_scaling(self))
        for text_label, reserved in ((self.status_label, STATUS_RESERVED_WIDTH), (self.caption, 40)):
            wraplength = max(200, width - reserved)
            if text_label.cget("wraplength") != wraplength:
                text_label.configure(wraplength=wraplength)

    def show_picture(self, index):
        self.current = index
        self.caption.configure(text=self.pictures[index][1])
        self.fit_preview()

    def fit_preview(self):
        if self.current is None:
            return
        picture = self.pictures[self.current][0]
        scaling = ctk.ScalingTracker.get_window_scaling(self)
        width = max(self.preview.winfo_width() / scaling - 8, 64)
        height = max(self.preview.winfo_height() / scaling - 8, 64)
        scale = min(width / picture.width, height / picture.height, 1.5)
        size = (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
        if getattr(self.preview, "shown", None) != (self.current, size):
            self.preview.shown = (self.current, size)
            self.preview.configure(text="", image=ctk.CTkImage(picture, size=size))

    # ----- actions -----

    def generate(self):
        if self.running:
            return
        if self.random_seed.get():
            self.variables["seed"].set(str(random.randrange(2**32)))
        try:
            settings = self.collect_settings()
            self.check_compatibility(settings)
            settings["flux"] = self.model_family() == model_info.FLUX
        except ValueError as error:
            self.set_status(str(error), error=True)
            return
        self.save_settings()
        self.started_at = time.time()
        self.step_text = "Loading model…"
        self.progress.set(0)
        self.set_running(True)
        self.set_status(self.step_text)
        threading.Thread(target=self.run_generation, args=(settings,), daemon=True).start()

    def open_help(self):
        if self.help_window is None or not self.help_window.winfo_exists():
            self.help_window = HelpWindow(self, self.settings["help_language"], self.set_help_language)
        else:
            self.help_window.bring_to_front()

    def set_help_language(self, language):
        self.settings["help_language"] = language
        self.save_settings()

    def cancel(self):
        threading.Thread(target=self.guarded, args=(comfy.interrupt, BASE_URL), daemon=True).start()

    def refresh_models(self):
        self.refresh_button.configure(state="disabled")
        threading.Thread(target=self.guarded, args=(lambda: self.events.put(("options", comfy.list_options(BASE_URL))),), daemon=True).start()

    def close(self):
        self.stop_event.set()
        self.save_settings()
        if self.server and self.server.poll() is None:
            self.server.terminate()
        self.destroy()

    # ----- worker threads -----

    def guarded(self, function, *args):
        try:
            function(*args)
        except comfy.ComfyError as error:
            self.events.put(("failed", str(error)))

    def run_monitor(self):
        read = monitor.create_reader()
        while not self.stop_event.wait(1.5):
            self.events.put(("reading", read()))

    def run_backend(self):
        if not comfy.is_up(BASE_URL):
            self.server = comfy.start_server(COMFY_PORT, LOG_PATH)
        while not comfy.is_up(BASE_URL):
            if self.server and self.server.poll() is not None:
                self.events.put(("failed", f"ComfyUI stopped during startup. See {LOG_PATH.name}."))
                return
            if self.stop_event.wait(1):
                return
        self.guarded(lambda: self.events.put(("options", comfy.list_options(BASE_URL))))
        comfy.listen_progress(BASE_URL, self.client_id, lambda step, total: self.events.put(("progress", (step, total))), self.stop_event)

    def run_generation(self, settings):
        try:
            prompt_id = comfy.submit(BASE_URL, settings, self.client_id)
            while (images := comfy.poll_result(BASE_URL, prompt_id)) is None:
                time.sleep(0.4)
            pictures = [(Image.open(io.BytesIO(comfy.fetch_image(BASE_URL, image))), image["filename"]) for image in images]
            strength = f"guidance {settings['guidance']:g}" if settings["flux"] else f"CFG {settings['cfg']:g}"
            parts = [settings["model"], f"{settings['width']}×{settings['height']}", f"{settings['steps']} steps", strength, settings["sampler"], f"seed {settings['seed']}"]
            parts += [f"{lora['name']} × {lora['strength']:g}" for lora in settings["loras"] if lora["name"] != comfy.NO_LORA and lora["strength"]]
            if settings["clip_skip"] > 1 and not settings["flux"]:
                parts.append(f"clip skip {settings['clip_skip']}")
            if settings["vae"] != comfy.CHECKPOINT_VAE:
                parts.append(f"VAE {settings['vae']}")
            caption = " · ".join(parts)
            self.events.put(("pictures", (pictures, caption)))
        except comfy.ComfyError as error:
            self.events.put(("failed", str(error)))

    def drain_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "reading":
                    self.show_reading(payload)
                elif kind == "options":
                    self.apply_options(payload)
                elif kind == "progress" and self.running:
                    step, total = payload
                    self.progress.set(step / total if total else 0)
                    self.step_text = f"Step {step} / {total}"
                elif kind == "pictures":
                    self.add_pictures(*payload)
                    self.progress.set(1)
                    self.set_running(False)
                    self.set_status(f"Done in {time.time() - self.started_at:.1f} s.")
                elif kind == "failed":
                    cancelled = payload == "Cancelled."
                    if self.running:
                        self.progress.set(0)
                        self.set_running(False)
                    self.set_status(payload, error=not cancelled)
        except queue.Empty:
            pass
        if self.running:
            self.set_status(f"{self.step_text} · {time.time() - self.started_at:.0f} s")
        if not self.stop_event.is_set():
            self.after(100, self.drain_events)


def main():
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    App().mainloop()


if __name__ == "__main__":
    main()
