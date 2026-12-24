# Arc Image Generator

A small text-to-image desktop app for Intel Arc GPUs on Windows. It runs
[ComfyUI](https://github.com/comfyanonymous/ComfyUI) on PyTorch's native XPU
backend and puts a native window on top of it: pick a model, add LoRAs, write
a prompt and a negative prompt, and generate. A monitor bar at the top shows GPU load,
GPU temperature, VRAM, CPU load and RAM while you work.

## Layout

```
app.py           Desktop window (CustomTkinter): monitor bar, form, preview
help_window.py   Help window with a section list and a language switch
help_content.py  Help texts in English and Indonesian
comfy.py         ComfyUI client: starts the server, REST calls, step progress
model_info.py    Base-model detection from safetensors headers
monitor.py       Hardware readings: CPU, RAM, GPU load, VRAM, GPU temperature
run.bat          Double-click launcher (no console window)
ComfyUI/         Upstream ComfyUI checkout (inference backend)
.venv/           Python 3.12 environment with PyTorch XPU
```

`settings.json` (last used form values) and `comfyui.log` (ComfyUI output) are
written next to these files at runtime.

## Requirements

- Windows 11 with an Intel Arc GPU and a current Arc graphics driver
- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Git

## Setup

```powershell
git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
uv pip install --python .venv\Scripts\python.exe -r ComfyUI\requirements.txt customtkinter
```

Model files go into subfolders of `ComfyUI\models`:

| Folder | What goes there | Required |
| --- | --- | --- |
| `checkpoints` | Full models, shown in the **Model** list | At least one |
| `loras` | LoRA add-ons, shown in the **LoRA** lists | No |
| `vae` | Standalone VAEs, shown in the **VAE** list | No |
| `embeddings` | Textual inversions, used as `embedding:filename` in a prompt | No |

Prefer `.safetensors` files. A LoRA, VAE or embedding is made for one base
model, so use it only with a checkpoint of the same base model (for example
an SDXL LoRA with an SDXL checkpoint).

Supported base models: SD 1.5 and everything SDXL-based (SDXL, Pony,
Illustrious, NoobAI, including v-prediction and Lightning/Turbo variants).
Flux, SD 3.5 and video models are not supported. See
[Tested with Civitai models](#tested-with-civitai-models) for what was run.

## Run

Double-click `run.bat`, or from a terminal:

```powershell
.venv\Scripts\python.exe app.py
```

The app starts ComfyUI in the background on `http://127.0.0.1:8188` (it reuses
one that is already running) and stops it again when the window is closed.

## Using the app

- **Model** lists every file in `ComfyUI\models\checkpoints`. The app reads
  the file's safetensors header and shows the base model under the list
  (`Base model: SDXL`, plus `v-prediction` where it applies). Selecting a
  model switches the size to that base model's native size. Flux and SD 3
  checkpoints are labelled as not supported and are refused on Generate.
- **Open folder** sits next to every section that takes your own files and
  opens its folder: `checkpoints` next to **Model**, `loras` next to **LoRA**,
  `vae` next to **VAE**, and `embeddings` (**Open embeddings folder**) next to
  **Prompt**. **Refresh lists** rereads those folders after you add files.
- **LoRA and strength** has three slots that are applied in order. The
  strength (-4 to 4, usually 0.5 to 1) is used for both the diffusion model
  and the text encoder. `None` or a strength of 0 skips the slot. Add the
  LoRA's trigger words to the prompt yourself. LyCORIS, LoKr and DoRA files
  work the same way. A LoRA whose base model differs from the checkpoint's is
  refused with a message.
- **VAE** replaces the VAE built into the checkpoint. `From checkpoint` keeps
  the built-in one.
- **Clip skip** stops the text encoder early: 1 uses every layer, 2 skips the
  last one. It matters for SD 1.5. For SDXL-based models ComfyUI already uses
  the second-to-last layer, so 1 and 2 give practically the same image.
- **Prompt** and **Negative prompt** are passed to the checkpoint's own text
  encoder. `embedding:filename` uses a file from `ComfyUI\models\embeddings`;
  a name that matches no file is reported before the run starts.
- **Size, Steps, CFG scale, Sampler, Scheduler, Seed, Images** map directly to
  the ComfyUI `EmptyLatentImage` and `KSampler` nodes.
- The progress bar follows the sampler step by step. **Cancel** interrupts the
  current run.
- Images are saved to `ComfyUI\output` with the `arcgen` prefix. Thumbnails of
  this session's images are listed under the preview.
- **Help** opens a window that explains every control in detail: models and
  base models, LoRA strength, prompts, size, steps, CFG scale, samplers,
  schedulers, seed, VAE, clip skip, which files you can add and where, and
  troubleshooting. A switch in its top-right corner changes the help language
  between English and Indonesian; the choice is remembered. The texts live in
  `help_content.py`.

## Monitor bar

| Tile | Source | Notes |
| --- | --- | --- |
| GPU load | Intel Level Zero Sysman (`ze_loader.dll`) | Busiest of the compute, render and media engine groups |
| GPU temperature | WDDM adapter perf data, as in Task Manager | Orange from 80 °C, red from 90 °C |
| VRAM | Intel Level Zero Sysman | Whole card, all processes. Orange from 95 %, red from 99 % |
| CPU load | `psutil` | All cores averaged |
| RAM | `psutil` | Orange from 85 %, red from 95 % |

Readings refresh every 1.5 seconds. A value the machine does not expose shows
as `n/a`. CPU temperature is not shown: Windows does not expose it without a
kernel driver. Fan speed and power draw are left out because the driver
reports no usable values for them on the Arc B580.

`python monitor.py` prints the raw readings once per second.

## Measured on Intel Arc B580 (12 GB)

Windows 11, PyTorch 2.16.0+xpu, ComfyUI 0.50.0, 25 steps, `euler_ancestral`,
CFG 7, one image. Times are for the whole request, as reported by ComfyUI.

| Model | Resolution | Very first run | After a model switch | Model already loaded | Sampling speed |
| --- | --- | --- | --- | --- | --- |
| DreamShaper 8 (SD 1.5) | 512 × 512 | 65.2 s | not measured | 5.0 s | 20.2 it/s |
| SDXL Base 1.0 | 1024 × 1024 | not measured | 18.7 s | 6.2 s | 4.3 it/s |

Both models load fully into VRAM (`full load: True`); nothing falls back to
the CPU. The very first run after installing is the slow one because the XPU
kernels are compiled and cached. During SDXL sampling the card read 99 %
compute load, about 63 °C and 8.7 of 11.8 GB VRAM.

## Tested with Civitai models

All files below were downloaded from civitai.com as `.safetensors` and run on
the Arc B580 with SFW prompts. "Loaded" is the time for one image once the
model is in VRAM; "switch" is the first image after selecting the model.

| Checkpoint | Base model | Settings | Switch | Loaded | Peak VRAM |
| --- | --- | --- | --- | --- | --- |
| Flat-2D Animerge v4.5 | SD 1.5 | 512 × 768, 25 steps, `euler_ancestral`, CFG 7, clip skip 2 | 14.5 s | 2.3 s | 5.7 GB |
| RealVisXL V5.0 | SDXL | 1024 × 1024, 25 steps, `dpmpp_2m_sde` + `karras`, CFG 5 | 38.2 s | 7.6 s | 10.8 GB |
| Pony Diffusion V6 XL | Pony | 1024 × 1024, 25 steps, `euler_ancestral`, CFG 7 | 27.2 s | 9.2 s | 10.6 GB |
| Nova Anime XL IL v19 | Illustrious | 832 × 1216, 25 steps, `euler_ancestral`, CFG 5.5 | 58.3 s | 7.4 s | 11.2 GB |
| WAI-SHUFFLE-NOOB v-pred | NoobAI (v-prediction) | 832 × 1216, 28 steps, `euler`, CFG 5 | 35.9 s | 8.3 s | 10.8 GB |
| DreamShaper XL Lightning | SDXL Lightning | 1024 × 1024, 6 steps, `dpmpp_sde` + `karras`, CFG 2 | 32.0 s | 3.9 s | 10.9 GB |

Add-ons, each compared against the same seed without it:

| File | Type | Used with | Result |
| --- | --- | --- | --- |
| `add_detail` | LoRA, SD 1.5 | DreamShaper 8 | Works at strength 1 and -1 |
| `add-detail-xl`, `pixel-art-xl` | LoRA, SDXL | RealVisXL, SDXL Base | Work, also stacked three at a time |
| Abstract Painting style | LoRA, Pony | Pony Diffusion V6 XL | Works |
| Illustrious stabilizer | LoRA, Illustrious | Nova Anime XL IL | Works |
| `badhands` | LoKr (LyCORIS), SDXL | RealVisXL | Works |
| `look` | DoRA, SDXL | RealVisXL | Works; 8 of 2096 tensors (two conv layers) were skipped by ComfyUI |
| `vae-ft-mse-840000` | VAE, SD 1.5 | Flat-2D Animerge | Works |
| `sdxl_vae` (fp16 fix) | VAE, SDXL | RealVisXL | Works |
| `easynegative` | Embedding, SD 1.5 | Flat-2D Animerge | Works |
| `negativeXL_D` | Embedding, SDXL | RealVisXL, Pony | Works |

Findings that shaped the app:

- File names are unreliable: Pony Diffusion V6 XL downloads as `v6.safetensors`.
  The base model is therefore read from the file itself.
- An SD 1.5 LoRA on an SDXL checkpoint does not fail in ComfyUI. Its text
  encoder part still applies and changes the image, so the app refuses the
  combination.
- A misspelled embedding name is ignored by ComfyUI with only a log warning,
  so the app checks the name first.
- V-prediction checkpoints are detected by ComfyUI itself; no setting needed.
- A Lightning checkpoint looks oversaturated at 25 steps and CFG 7 and clean
  at 6 steps and CFG 2.
- On Pony, clip skip 1 and 2 differed by 0.9 on a 0 to 255 scale.
- A LoRA adds about 2 seconds on the first run after it is chosen or changed
  and nothing afterwards.
- Some Civitai files can only be downloaded when logged in. Download those in
  your browser and put them in the folders above.

`python model_info.py` lists every checkpoint and LoRA with its detected base
model.

## Notes

- ComfyUI binds to `127.0.0.1` only.
- Loading a different model takes about 15 seconds for SD 1.5 and half a
  minute to a minute for SDXL-size checkpoints, and the very first
  generation after setup takes about a minute.
- The full ComfyUI node editor stays available at `http://127.0.0.1:8188`
  while the app is open.

## License

GPL-3.0, see [LICENSE](LICENSE). ComfyUI and the model files you download
have their own licenses.
