# Using an NVIDIA GPU in Python ML projects (Windows)

A reusable checklist, written while moving VideoRAG onto a **GTX 1650 (4 GB)**.
It applies to any project using PyTorch, sentence-transformers / Hugging Face,
faster-whisper, or ONNX Runtime.

---

## 1. Check the GPU and driver

```powershell
nvidia-smi
```

Look at **CUDA Version** in the top-right corner (here: 13.3). That's the *newest*
CUDA version reported by the driver. A usable configuration also depends on the
GPU architecture and the libraries required by each inference engine. Verify
PyTorch and CTranslate2 separately; a successful PyTorch check does not establish
that all Whisper runtime libraries are available.

## 2. Install PyTorch with CUDA (the step that's easy to miss)

`pip install torch` from PyPI on Windows gives you the **CPU-only** build (`2.x.x+cpu`).
Everything then runs on the CPU, with no error message. Install from PyTorch's own index instead:

```powershell
.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

- `cu128` = CUDA 12.8. Pick the newest `cuXXX` the PyTorch site lists that isn't above
  your driver's CUDA version (https://pytorch.org/get-started/locally/).
- It's a ~2.9 GB download **per virtual environment**.
- If torch is already installed as `+cpu`, add `--force-reinstall --no-deps` so only torch is swapped.
- Later `pip install -r requirements.txt` runs keep it: `torch==2.10.0` is satisfied by
  `2.10.0+cu128`. Only an upgrade or force-reinstall from PyPI brings the CPU build back.

**Verify:**

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The original test machine reported `2.10.0+cu128 True NVIDIA GeForce GTX 1650`.
If CUDA is unavailable, inspect both the installed build and driver/device support.
These are historical setup notes; hardware performance numbers were not rerun
during the restructuring. See [operations](docs/operations.md) for dependency scope.

To make it repeatable in a project, add a `requirements-gpu.txt`:

```text
--extra-index-url https://download.pytorch.org/whl/cu128
torch==2.10.0+cu128
-r requirements.txt
```

## 3. Use the GPU in code

**Device check with a fallback** (so the same code runs on machines without a GPU):

```python
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
```

**PyTorch / Hugging Face transformers:** move the model and its inputs: `model.to(device)`, `inputs.to(device)`.

**sentence-transformers** (embeddings, CLIP, cross-encoders) picks CUDA automatically when torch
has it. You can also set it explicitly:

```python
from sentence_transformers import SentenceTransformer, CrossEncoder
model = SentenceTransformer("all-mpnet-base-v2", device=device)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2", device=device)
```

**faster-whisper** (CTranslate2, not torch) has its own CUDA check:

```python
import ctranslate2
from faster_whisper import WhisperModel
on_gpu = ctranslate2.get_cuda_device_count() > 0
model = WhisperModel("base", device="cuda" if on_gpu else "cpu",
                     compute_type="int8_float16" if on_gpu else "int8")
```

`int8_float16` was **1.7× faster** than `float16` on the GTX 1650 and uses less memory.
It needs cuBLAS 12 / cuDNN 9 DLLs. If loading fails with a missing `cublas64_12.dll` or `cudnn*.dll`,
run `import torch` before creating the model: the CUDA build of torch ships those DLLs.

**ONNX Runtime** (RapidOCR, many exported models):

```powershell
.venv\Scripts\python.exe -m pip uninstall -y onnxruntime
.venv\Scripts\python.exe -m pip install onnxruntime-gpu
```

```python
import torch            # or: import onnxruntime; onnxruntime.preload_dlls()
import onnxruntime as ort
sess = ort.InferenceSession("model.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print(sess.get_providers())   # make sure CUDA really is first; it falls back to CPU silently
```

Never install `onnxruntime` and `onnxruntime-gpu` side by side; they overwrite each other.

## 4. Measure before keeping it: the GPU is not always faster

| Workload (VideoRAG, GTX 1650 vs laptop CPU) | CPU | GPU | Keep on GPU? |
|---|---|---|---|
| Whisper `base` transcription | 6× real time | **23×** real time | ✅ |
| CLIP image embeddings (320 frames) | 19.1 s | **3.6 s** | ✅ |
| RapidOCR (per frame) | **0.40 s** | 0.62 s (best setting) | ❌ kept on CPU |

Small models fed different-sized inputs on every call (like OCR text crops) spend more time
copying data and launching GPU work than computing. Large batched work of a fixed shape
(embeddings, transcription) is where the GPU wins. Time a few real samples on both before switching.

A minimal timing pattern:

```python
import time, torch
torch.cuda.synchronize(); t = time.perf_counter()
run_the_thing()
torch.cuda.synchronize(); print(f"{time.perf_counter() - t:.2f}s")
```

Always throw away the first call (warm-up: model load, kernel selection).

## 5. GPU memory (4 GB is enough for small models)

- VideoRAG's Whisper `base` + MPNet + cross-encoder + CLIP peaked at **~1 GB**.
- Check usage: `nvidia-smi`, or `torch.cuda.max_memory_allocated() / 2**20` (MB) in code.
- `CUDA out of memory` → lower `batch_size`, use `float16` / `int8` weights, or load fewer models at once.
  Whisper `small` fits in 4 GB; `medium` is borderline; `large` will not fit.

## 6. Quick troubleshooting

| Symptom | Cause / fix |
|---|---|
| `torch.cuda.is_available()` is `False` | CPU wheel installed (`+cpu`); redo step 2 |
| Same, but the wheel is `+cu128` | Driver too old for that CUDA; update the NVIDIA driver or use an older `cuXXX` |
| ONNX warning "shifted to CPUExecutionProvider" | CUDA/cuDNN DLLs not found; `import torch` first or call `onnxruntime.preload_dlls()` |
| `Could not load library cudnn_ops64_9.dll` | Same as above |
| GPU code is slower | See section 4: some workloads don't benefit |
