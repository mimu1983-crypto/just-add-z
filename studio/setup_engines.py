#!/usr/bin/env python3
"""Downloads the free local engines Just Add Z can use, and sets them up.

    python setup_engines.py --list                          what each part is, its size and licence
    python setup_engines.py --dir C:/3DStudio --parts 3d,video

Every file comes from its official page (a GitHub release or a Hugging Face model
page) at one fixed version. The model files are checked against the sizes and SHA-256
sums written down in this script, so a file replaced on its page is refused. A download
that breaks off carries on from where it stopped the next time. Progress is written
to <dir>/setup-status.json, which Just Add Z reads to show it.
"""
import argparse
import concurrent.futures as cf
import fnmatch
import hashlib
import json
import re
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

COMFY_TAG = "v0.47.0"  # the ComfyUI release this studio was tested with
COMFY_ASSET = "ComfyUI_windows_portable_nvidia.7z"
COMFY_DIR = "ComfyUI_windows_portable"
COMFY_MARK = "just-add-z-complete.txt"  # written into the folder once all of it is unpacked
UA = "just-add-z-setup/1.0"

PARTS = {
    "3d": {
        "title": "3D models: Pixal3D (one picture or four views) and TRELLIS.2, run by ComfyUI",
        "licence": "MIT (ComfyUI itself: GPL-3.0)",
        "comfy": True,
        "files": [
            ("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_int8_convrot.safetensors", "diffusion_models"),
            ("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_multiview_int8_convrot.safetensors", "diffusion_models"),
            ("Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_int8_convrot.safetensors", "diffusion_models"),
            ("Comfy-Org/Pixal3D", "vae/trellis_2_shape_vae_bf16.safetensors", "vae"),
            ("Comfy-Org/Pixal3D", "vae/trellis_2_texture_vae_bf16.safetensors", "vae"),
            ("Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors", "clip_vision"),
            ("Comfy-Org/MoGe", "geometry_estimation/moge_2_vitl_normal_fp16.safetensors", "geometry_estimation"),
            ("Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors", "background_removal"),
        ],
    },
    "pictures": {
        "title": "Picture maker: FLUX.2 klein 4B (pictures for people without Codex)",
        "licence": "Apache-2.0",
        "comfy": True,
        "files": [
            ("Comfy-Org/Flux-2-Klein-4B", "split_files/diffusion_models/flux-2-klein-4b.safetensors", "diffusion_models"),
            ("Comfy-Org/Flux-2-Klein-4B", "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders"),
            ("Comfy-Org/Flux-2-Klein-4B", "split_files/vae/flux2-vae.safetensors", "vae"),
        ],
    },
    "video": {
        "title": "Effects video: Wan 2.2 5B (one picture of fire or smoke becomes a flipbook)",
        "licence": "Apache-2.0",
        "comfy": True,
        "files": [
            ("Comfy-Org/Wan-2.2", "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", "diffusion_models"),
            ("Comfy-Org/Wan-2.2", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"),
            ("Comfy-Org/Wan-2.2", "split_files/vae/wan2.2_vae.safetensors", "vae"),
        ],
    },
}

# Every Hugging Face page at one fixed version (read 2026-12-29; none had changed its files since this studio was tested).
# The sizes and SHA-256 sums stand here and are not asked from the page, so a file that is swapped there later is refused.
# To take a newer version: change the commit and the sums together, after looking at what changed.
HF_COMMITS = {
    "Comfy-Org/Pixal3D": "18e1dedea2294d98e81a74897e6e760fb268ac07",
    "Comfy-Org/TRELLIS.2": "430a9d09b2416687018c8fe8edced2ad4858a439",
    "Comfy-Org/MoGe": "1484985258ba7ef45c314144fcf0e90924ffbf44",
    "Comfy-Org/BiRefNet": "884af709e9b795d89dafbf97f29c8d6a2386f5c6",
    "Comfy-Org/Flux-2-Klein-4B": "5b3abca5c0dc1ecd4eaf3340868d09063fc1c965",
    "Comfy-Org/Wan-2.2": "5df3a4a3ed0628002308022198249dbbbd045d09",
    "VAST-AI/SkinTokens": "79736cad0fd84de384d5eede659b4ebd24effe33",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "nvidia/Kimodo-SOMA-RP-v1.2": "0e3c89024d896064b6851201373f7834784a386b",
    "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp": "31474e395ada192e8ed1586db6be79fb3b70c9c0",
    "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised": "baa8ebf04a1c2500e61288e7dad65e8ae42601a7",
    "meta-llama/Meta-Llama-3-8B-Instruct": "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
}
HF_FILES = {
    "Comfy-Org/Pixal3D": {
        "diffusion_models/pixal3d_int8_convrot.safetensors":
            (5584555824, "4621eac3b715484f79303c7152af641fe0b2b14f4d0e3d394fd6922d00f955ec"),
        "diffusion_models/pixal3d_multiview_int8_convrot.safetensors":
            (5584555824, "6b1eb3328930d921d3b57508d9c46cceec1c174dcedeebc14f176ab67d49f477"),
        "vae/trellis_2_shape_vae_bf16.safetensors":
            (1095844024, "de0cb4949a76c59ee5c091a995a69bcc8c51d5aeda939f0c641a50d2a72341f4"),
        "vae/trellis_2_texture_vae_bf16.safetensors":
            (948461364, "714e5ebf094a610e12a8e3b5175c18a62f37f6ea4218acb6073644456b73ab0e"),
        "clip_vision/dino_v3_L_naf_fp32.safetensors":
            (1215214176, "4ad2ec4e0879a5b5b04cd97325cc37da954a7b6edca5170b86510f17f2b2290f"),
    },
    "Comfy-Org/TRELLIS.2": {
        "diffusion_models/trellis_2_int8_convrot.safetensors":
            (5253048192, "d01952ad137213f6a868f86b6b877026276f84af5eec23069217475a0bad3a31"),
    },
    "Comfy-Org/MoGe": {
        "geometry_estimation/moge_2_vitl_normal_fp16.safetensors":
            (661859924, "cb1a692d03235671e959e81360d7b4d9f44aefadb1f852d6ca6aa17799d5e31f"),
    },
    "Comfy-Org/BiRefNet": {
        "background_removal/birefnet.safetensors":
            (444473596, "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154"),
    },
    "Comfy-Org/Flux-2-Klein-4B": {
        "split_files/diffusion_models/flux-2-klein-4b.safetensors":
            (7751105712, "ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343"),
        "split_files/text_encoders/qwen_3_4b.safetensors":
            (8044982048, "6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a"),
        "split_files/vae/flux2-vae.safetensors":
            (336211292, "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"),
    },
    "Comfy-Org/Wan-2.2": {
        "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors":
            (9999658848, "456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e"),
        "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors":
            (6735906897, "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
        "split_files/vae/wan2.2_vae.safetensors":
            (1409400960, "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156"),
    },
    "VAST-AI/SkinTokens": {
        "experiments/skin_vae_2_10_32768/last.ckpt":
            (487311745, "4843f49e58afff88345806b94ca82e6cc9d8def6e7432e2853c677b154de0ed4"),
        "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt":
            (1131603979, "f4e4706a11cfb520cdde65156a0358545e4fbf8f36237aca01ea5e79d5cb5692"),
    },
}

# ---------------------------------------------------------------- status file
_lock = threading.Lock()
status = {"state": "starting", "parts": [], "files": {}, "error": None, "updated": 0}
status_path = None


def save_status():
    with _lock:
        status["updated"] = time.time()
        data = json.dumps(status, indent=1)
    tmp = status_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
    os.replace(tmp, status_path)


def set_file(name, **kw):
    with _lock:
        status["files"].setdefault(name, {}).update(kw)


def say(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- web helpers
def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def hf_files(repo):
    """{path: (size, sha256)} for every file of a Hugging Face model page, at its fixed version (for the sizes shown)."""
    j = get_json(f"https://huggingface.co/api/models/{repo}/revision/{HF_COMMITS[repo]}?blobs=true")
    out = {}
    for s in j.get("siblings", []):
        lfs = s.get("lfs") or {}
        out[s["rfilename"]] = (lfs.get("size") or s.get("size"), lfs.get("sha256"))
    return out


def hf_pinned(repo, path):
    """(url, size, sha256) of one file at the version written down above."""
    size, sha = HF_FILES[repo][path]
    return f"https://huggingface.co/{repo}/resolve/{HF_COMMITS[repo]}/{path}", size, sha


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch(name, url, dest, size, sha256):
    """Downloads url to dest, carrying on from a partial file, then checks it."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and (not size or os.path.getsize(dest) == size):
        set_file(name, state="checking", done=size, total=size)
        if not sha256 or file_sha256(dest) == sha256:
            set_file(name, state="done")
            return
        os.remove(dest)
    part = dest + ".part"
    for attempt in range(1, 7):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if size and have > size:
            os.remove(part)
            have = 0
        set_file(name, state="downloading", done=have, total=size)
        if size and have == size:
            break  # all of it is here already (asking for the rest would only give an error): go on to the check
        try:
            headers = {"User-Agent": UA}
            if have:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    have = 0  # the server sent the whole file again
                with open(part, "ab" if have else "wb") as f:
                    done = have
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                        done += len(b)
                        set_file(name, done=done)
            if size and os.path.getsize(part) != size:
                raise IOError(f"got {os.path.getsize(part)} of {size} bytes")
            break
        except Exception as e:  # network trouble: wait and carry on from where it stopped
            if attempt == 6:
                set_file(name, state="error", error=str(e))
                raise
            say(f"{name}: {e}; trying again ({attempt}/5)")
            time.sleep(min(60, 5 * attempt))
    set_file(name, state="checking")
    if sha256:
        got = file_sha256(part)
        if got != sha256:
            os.remove(part)
            set_file(name, state="error", error="checksum does not match; the file was removed")
            raise IOError(f"{name}: checksum does not match")
    os.replace(part, dest)
    set_file(name, state="done", done=size, total=size)


# ---------------------------------------------------------------- ComfyUI
def comfy_ready(root):
    """Whether ComfyUI is unpacked to the end. The archive is only removed after that, so a folder without the
    mark whose archive is still there is a half-unpacked one."""
    base = os.path.join(root, COMFY_DIR)
    if not os.path.exists(os.path.join(base, "python_embeded", "python.exe")):
        return False
    return os.path.exists(os.path.join(base, COMFY_MARK)) or not os.path.exists(os.path.join(root, "downloads", COMFY_ASSET))


def comfy_job(root):
    """(name, url, dest, size, sha256) for the ComfyUI portable build, or None if it is there."""
    if comfy_ready(root):
        set_file(COMFY_ASSET, state="done", done=1, total=1)
        return None
    rel = get_json(f"https://api.github.com/repos/comfyanonymous/ComfyUI/releases/tags/{COMFY_TAG}")
    asset = next(a for a in rel["assets"] if a["name"] == COMFY_ASSET)
    digest = asset.get("digest") or ""
    sha = digest.split(":", 1)[1] if digest.startswith("sha256:") else None
    return (COMFY_ASSET, asset["browser_download_url"], os.path.join(root, "downloads", COMFY_ASSET), asset["size"], sha)


def move_folder(src, dst):
    for attempt in range(1, 7):
        try:
            return os.rename(src, dst)
        except PermissionError:  # Windows, while a virus scanner still reads the new files
            if attempt == 6:
                raise
            time.sleep(3)


def unpack_comfy(root):
    archive = os.path.join(root, "downloads", COMFY_ASSET)
    target = os.path.join(root, COMFY_DIR)
    if comfy_ready(root):
        return
    set_file(COMFY_ASSET, state="unpacking")
    say("Unpacking ComfyUI...")
    # Into a folder of its own first (a short name: Windows paths have a limit), so a stop halfway leaves nothing that looks finished.
    tmp = os.path.join(root, "_unpack")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    r = subprocess.run(["tar", "-xf", archive, "-C", tmp], capture_output=True, text=True)
    fresh = os.path.join(tmp, COMFY_DIR)
    if r.returncode != 0 or not os.path.exists(os.path.join(fresh, "python_embeded", "python.exe")):
        raise RuntimeError("Could not unpack ComfyUI: " + (r.stderr or r.stdout).strip()[:400])
    with open(os.path.join(fresh, COMFY_MARK), "w", encoding="utf-8") as f:
        f.write(f"ComfyUI {COMFY_TAG}, unpacked by Just Add Z. Keep this file.\n")
    if os.path.exists(target):  # the half-unpacked one: moved aside, not deleted, in case something in it is the person's
        n = 1
        while os.path.exists(f"{target}-old{n}"):
            n += 1
        move_folder(target, f"{target}-old{n}")
        say(f"The unfinished ComfyUI folder is now {target}-old{n}; you can delete it.")
    move_folder(fresh, target)
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        os.remove(archive)
    except OSError:  # held by a virus scanner, say: the mark already tells that ComfyUI is complete
        pass
    set_file(COMFY_ASSET, state="done")


def write_model_paths(root):
    """ComfyUI finds the models in <root>/models, so they stay put when ComfyUI is updated."""
    base = os.path.join(root, "models").replace("\\", "/") + "/"
    folders = ["diffusion_models", "vae", "clip_vision", "text_encoders", "geometry_estimation", "background_removal", "loras"]
    lines = ["3dstudio:", f"    base_path: {base}"] + [f"    {d}: {d}/" for d in folders]
    with open(os.path.join(root, "extra_model_paths.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- auto-rig (SkinTokens)
SKINTOKENS_GIT = "https://github.com/VAST-AI-Research/SkinTokens.git"
SKINTOKENS_COMMIT = "273b691d35989d71cd17ff2895fdc735097b92d1"  # the version this studio was tested with
SKINTOKENS_WEIGHTS = [
    "experiments/skin_vae_2_10_32768/last.ckpt",
    "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt",
]
WIN = os.name == "nt"
# flash-attn has no official Windows build; PyTorch's own attention does the same sum.
_HAS_FLASH = '__import__("importlib.util").util.find_spec("flash_attn")'
SKINTOKENS_PATCHES = [
    ("src/model/skin_vae_model.py",
     "except Exception as e:\n    from flash_attn.flash_attn_interface import flash_attn_func as _flash_attn_func\n"
     "    def flash_attn_func(*args, **kwargs):\n        res = _flash_attn_func(*args, **kwargs)\n        return res, None\n",
     "except Exception as e:\n    try:\n        from flash_attn.flash_attn_interface import flash_attn_func as _flash_attn_func\n"
     "        def flash_attn_func(*args, **kwargs):\n            res = _flash_attn_func(*args, **kwargs)\n            return res, None\n"
     "    except Exception:  # no flash-attn here, so PyTorch's attention does it\n"
     "        def flash_attn_func(q, k, v):\n"
     "            q, k, v = q.transpose(1, 2), k.transpose(1, 2).to(q.dtype), v.transpose(1, 2).to(q.dtype)\n"
     "            return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous(), None\n"),
    ("src/model/tokenrig.py",
     "except Exception as e:\n    from flash_attn.flash_attn_interface import flash_attn_func as _flash_attn_func\n"
     "    def flash_attn_func(*args, **kwargs):\n        res = _flash_attn_func(*args, **kwargs)\n        return res, None\n",
     "except Exception as e:\n    try:\n        from flash_attn.flash_attn_interface import flash_attn_func as _flash_attn_func\n"
     "        def flash_attn_func(*args, **kwargs):\n            res = _flash_attn_func(*args, **kwargs)\n            return res, None\n"
     "    except Exception:  # no flash-attn here, so PyTorch's attention does it\n"
     "        def flash_attn_func(q, k, v):\n"
     "            q, k, v = q.transpose(1, 2), k.transpose(1, 2).to(q.dtype), v.transpose(1, 2).to(q.dtype)\n"
     "            return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous(), None\n"),
    ("src/model/tokenrig.py",
     'attn_implementation="flash_attention_2"',
     f'attn_implementation=("flash_attention_2" if {_HAS_FLASH} else "sdpa")'),
    ("src/server/spec.py",
     '_attn_implementation="flash_attention_2"',
     f'_attn_implementation=("flash_attention_2" if {_HAS_FLASH} else "sdpa")'),
    ("demo.py", "num_workers=1,", "num_workers=0,"),  # no worker processes: simpler and safe on Windows
]


def run(cmd, **kw):
    say("> " + " ".join(cmd))
    r = subprocess.run(cmd, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{os.path.basename(cmd[0])} stopped with code {r.returncode}")


def _code(s):
    """The text without end-of-line comments: a patch whose comment was reworded is still the same patch."""
    return re.sub(r"[ \t]+#[^\n]*", "", s)


def patch_skintokens(st):
    for rel, old, new in SKINTOKENS_PATCHES:
        p = os.path.join(st, rel)
        with open(p, encoding="utf-8") as f:
            text = f.read()
        if new in text or _code(new) in _code(text):
            continue
        if old not in text:
            raise RuntimeError(f"SkinTokens changed: {rel} no longer has the line this setup fixes.")
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(text.replace(old, new, 1))


def python_env(root, folder):
    """uv, its settings and the Python of <folder>/.venv (Python 3.11, made if missing); all of it stays in <root>."""
    tools = os.path.join(root, "tools")
    uv = os.path.join(tools, "Scripts" if WIN else "bin", "uv.exe" if WIN else "uv")
    if not os.path.exists(uv):
        run([sys.executable, "-m", "venv", tools])
        run([os.path.join(tools, "Scripts" if WIN else "bin", "python"), "-m", "pip", "install", "--disable-pip-version-check", "uv"])
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=os.path.join(root, "python"), UV_CACHE_DIR=os.path.join(root, "uv-cache"))
    venv = os.path.join(folder, ".venv")
    py = os.path.join(venv, "Scripts" if WIN else "bin", "python.exe" if WIN else "python")
    if not os.path.exists(py):
        run([uv, "venv", "--python", "3.11", venv], env=env)
    return uv, env, py


def git_at(url, folder, commit):
    """A copy of a GitHub project at one tested version."""
    if not os.path.isdir(os.path.join(folder, ".git")):
        run(["git", "clone", "--depth", "1", url, folder])
    head = subprocess.run(["git", "-C", folder, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != commit:
        run(["git", "-C", folder, "fetch", "--depth", "1", "origin", commit])
        run(["git", "-C", folder, "checkout", "--force", commit])


def setup_rig(root):
    name = "SkinTokens (auto-rig)"
    set_file(name, state="downloading", done=0, total=0)
    st = os.path.join(root, "SkinTokens")
    git_at(SKINTOKENS_GIT, st, SKINTOKENS_COMMIT)
    patch_skintokens(st)

    uv, env, py = python_env(root, st)
    set_file(name, state="installing")
    run([uv, "pip", "install", "--python", py, "torch==2.7.0", "torchvision==0.22.0",
         "--index-url", "https://download.pytorch.org/whl/cu128"], env=env)
    # scipy is used by SkinTokens but missing from its requirements.txt (commit 273b691, May 2026), and
    # newer diffusers (no more models.normalization.LayerNorm) and transformers 5 break it.
    run([uv, "pip", "install", "--python", py, "-r", os.path.join(st, "requirements.txt"), "scipy",
         "diffusers>=0.35,<0.36", "transformers>=4.57,<4.58"], env=env)

    # These .ckpt files are opened in a way that would run code hidden in them, so only the known ones get in.
    for path in SKINTOKENS_WEIGHTS:
        url, size, sha = hf_pinned("VAST-AI/SkinTokens", path)
        fetch(os.path.basename(os.path.dirname(path)), url, os.path.join(st, *path.split("/")), size, sha)
    # Only the Qwen3-0.6B settings files (no weights): the rig model brings its own.
    run([py, "-c", "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-0.6B', "
         f"revision='{HF_COMMITS['Qwen/Qwen3-0.6B']}', "
         "local_dir='models/Qwen3-0.6B', ignore_patterns=['*.bin', '*.safetensors'])"], cwd=st, env=env)
    set_file(name, state="done")


# ---------------------------------------------------------------- motions from words (NVIDIA Kimodo)
KIMODO_GIT = "https://github.com/nv-tlabs/kimodo.git"
KIMODO_COMMIT = "e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"  # 2026-10-15, the version this studio was tested with
KIMODO_PAGES = ["nvidia/Kimodo-SOMA-RP-v1.2", "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
                "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"]
LLAMA_REPO = "meta-llama/Meta-Llama-3-8B-Instruct"
LLAMA_FILES = ["*.json", "model-*.safetensors"]  # what transformers loads; the page's original/ folder (16 GB more) is not needed
LLAMA_PAGE = "https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct"
# Runs in Kimodo's Python. Llama 3 is gated: it needs the person's own Hugging Face sign-in (hf auth login), which
# huggingface_hub reads by itself; this never prints or passes the token. Exit 4: not signed in; 3: no access yet.
HF_FETCH = """import os, sys
from huggingface_hub import get_token, snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError
repo, commit, gated, patterns = sys.argv[1], sys.argv[2], sys.argv[3] == "gated", sys.argv[4:] or None
if gated and not get_token():
    print("Not signed in to Hugging Face."); sys.exit(4)
try:
    snap = snapshot_download(repo_id=repo, revision=commit, allow_patterns=patterns, token=None if gated else False)
    # Kimodo asks the download cache for "main" (offline): that is this version here.
    refs = os.path.join(os.path.dirname(os.path.dirname(snap)), "refs")
    os.makedirs(refs, exist_ok=True)
    with open(os.path.join(refs, "main"), "w") as f:
        f.write(commit)
except RepositoryNotFoundError as e:  # also a gated page the account has no access to
    print(e); sys.exit(3)
"""


def fetch_hf(py, env, root, repo, label, gated=False, patterns=()):
    """Downloads a Hugging Face model page into <root>/hf-cache with Kimodo's Python, showing the progress."""
    folder = os.path.join(root, "hf-cache", "models--" + repo.replace("/", "--"))
    try:
        total = sum(s or 0 for p, (s, _) in hf_files(repo).items() if not patterns or any(fnmatch.fnmatch(p, x) for x in patterns))
    except Exception:  # the size is only for the progress bar
        total = 0
    set_file(label, state="downloading", done=0, total=total)
    stop = threading.Event()

    def watch():
        while not stop.wait(1.0):
            got = 0
            for dp, _, fs in os.walk(folder):
                for f in fs:
                    try:
                        got += os.path.getsize(os.path.join(dp, f))
                    except OSError:
                        pass
            set_file(label, done=min(got, total) if total else got)

    threading.Thread(target=watch, daemon=True).start()
    try:
        r = subprocess.run([py, "-c", HF_FETCH, repo, HF_COMMITS[repo], "gated" if gated else "open", *patterns], env=env)
    finally:
        stop.set()
    if r.returncode == 0:
        set_file(label, state="done", done=total, total=total)
        return
    if r.returncode == 4:
        msg = (f"Llama 3 needs your free Hugging Face sign-in on this PC. Ask for access at {LLAMA_PAGE}, then sign in "
               f"with: {os.path.join(os.path.dirname(py), 'hf')} auth login, and set up Kimodo again.")
    elif r.returncode == 3:
        msg = (f"Your Hugging Face account has no access to Llama 3 yet. Ask for it at {LLAMA_PAGE} (Meta answers by hand), "
               "then set up Kimodo again.")
    else:
        msg = f"{repo} did not download (code {r.returncode})."
    set_file(label, state="error", error=msg)
    raise RuntimeError(msg)


def setup_motion(root):
    name = "Kimodo (motions from words)"
    set_file(name, state="downloading", done=0, total=0)
    km = os.path.join(root, "Kimodo")
    git_at(KIMODO_GIT, km, KIMODO_COMMIT)
    uv, env, py = python_env(root, km)
    set_file(name, state="installing")
    run([uv, "pip", "install", "--python", py, "torch==2.7.0", "--index-url", "https://download.pytorch.org/whl/cu128"], env=env)
    # Kimodo's foot clean-up is a C++ part that needs CMake and a compiler; Just Add Z runs Kimodo without it.
    run([uv, "pip", "install", "--python", py, "-e", km], env=dict(env, SKIP_MOTION_CORRECTION_IN_SETUP="1"))
    set_file(name, state="done")
    hf = dict(env, HF_HUB_CACHE=os.path.join(root, "hf-cache"), HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    for repo in KIMODO_PAGES:
        fetch_hf(py, hf, root, repo, repo.split("/")[1])
    fetch_hf(py, hf, root, LLAMA_REPO, "Llama 3 8B Instruct (reads the words)", gated=True, patterns=LLAMA_FILES)


# ---------------------------------------------------------------- main
def listing():
    for key, p in PARTS.items():
        total = 0
        for repo, path, _ in p["files"]:
            total += HF_FILES[repo][path][0]
        print(f"{key:9} {total / 1e9:6.2f} GB  {p['licence']:28} {p['title']}")
    print(f"{'comfyui':9} about 2.1 GB  GPL-3.0                      ComfyUI {COMFY_TAG}, the program that runs the models")
    print(f"{'rig':9} about 8.7 GB  MIT                          Auto-rig: SkinTokens 1.6 GB plus its Python packages (about 7 GB)")
    print(f"{'motion':9} about 20.5 GB NVIDIA Open Model, Llama 3       Motions from words: Kimodo 1.1 GB, LLM2Vec 0.35 GB, "
          "Llama 3 8B 16.1 GB (gated: needs your Hugging Face access), Python packages about 3 GB")


def main():
    global status_path
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=os.path.join(os.path.expanduser("~"), "3DStudio"))
    ap.add_argument("--parts", default="3d")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.list:
        return listing()
    parts = [p.strip() for p in a.parts.split(",") if p.strip()]
    rig, motion = "rig" in parts, "motion" in parts  # set up by their own steps, not as files for ComfyUI
    parts = [p for p in parts if p not in ("rig", "motion")]
    unknown = [p for p in parts if p not in PARTS]
    if unknown:
        sys.exit(f"Unknown part(s): {', '.join(unknown)}. Parts: {', '.join(PARTS)}, rig, motion")
    root = os.path.abspath(a.dir)
    os.makedirs(root, exist_ok=True)
    own = [p for p, on in (("rig", rig), ("motion", motion)) if on]
    status_path = os.path.join(root, "setup-status.json" if parts else f"setup-status-{'-'.join(own)}.json")
    status["parts"] = parts + own
    status["state"] = "downloading"
    save_status()

    stop = threading.Event()

    def ticker():
        while not stop.wait(1.0):
            save_status()

    t = threading.Thread(target=ticker, daemon=True)
    t.start()
    try:
        jobs = []
        need_comfy = any(PARTS[p]["comfy"] for p in parts)
        cj = comfy_job(root) if need_comfy else None
        if cj:
            jobs.append(cj)
        for p in parts:
            for repo, path, folder in PARTS[p]["files"]:
                url, size, sha = hf_pinned(repo, path)
                name = os.path.basename(path)
                dest = os.path.join(root, "models", folder, name)
                jobs.append((name, url, dest, size, sha))
        for name, _, _, size, _ in jobs:
            set_file(name, state="waiting", done=0, total=size)
        total = sum(j[3] or 0 for j in jobs)
        say(f"{len(jobs)} files, {total / 1e9:.2f} GB, into {root}")
        with cf.ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            futures = {ex.submit(fetch, *j): j[0] for j in jobs}
            for fu in cf.as_completed(futures):
                fu.result()
                say(f"done: {futures[fu]}")
        if need_comfy:
            unpack_comfy(root)
            write_model_paths(root)
        if rig:
            setup_rig(root)
        if motion:
            setup_motion(root)
        status["state"] = "done"
        say("All done.")
    except BaseException as e:
        status["state"] = "error"
        status["error"] = str(e)[:500]
        say(f"Stopped: {e}")
        raise
    finally:
        stop.set()
        save_status()


if __name__ == "__main__":
    main()
