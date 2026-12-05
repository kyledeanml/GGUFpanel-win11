"""
GGUFpanel LLM & Diffusion Image Inference Engine
Supports:
1. Automatic llama-server launch with GPU offloading (--n-gpu-layers) & health-check polling
2. Native llama-cpp-python (if installed)
3. Direct OpenAI-compatible / local GGUF server streaming client with multi-turn history
4. Text-to-image / image-editing generation via stable-diffusion.cpp (sd-cli) with CUDA
"""

import os
import re
import socket
import stat
import sys
import subprocess
import threading
import time
import json
import urllib.parse
import urllib.request
import urllib.error
from typing import Callable, Optional, Dict, Any, List

from gguf_image_profiles import IMAGE_PROFILES

def _detect_cuda_via_nvidia_smi():
    """Fallback NVIDIA GPU detection via nvidia-smi when PyTorch is not installed."""
    try:
        kwargs = {"capture_output": True, "text": True, "timeout": 3}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            **kwargs,
        )
        if res.returncode == 0 and res.stdout.strip():
            first_line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 2:
                name = parts[0]
                vram_gb = round(float(parts[1]) / 1024.0, 1)
                return True, name, vram_gb
    except Exception:
        pass
    return False, "CPU", 0


try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
    CUDA_DEVICE_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else "CPU"
    CUDA_VRAM_GB = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if CUDA_AVAILABLE else 0
except ImportError:
    CUDA_AVAILABLE, CUDA_DEVICE_NAME, CUDA_VRAM_GB = _detect_cuda_via_nvidia_smi()

if not CUDA_AVAILABLE:
    CUDA_AVAILABLE, CUDA_DEVICE_NAME, CUDA_VRAM_GB = _detect_cuda_via_nvidia_smi()


class GGUFEngine:
    """Manages GGUF LLM and Diffusion (stable-diffusion.cpp) processes and GPU offloading."""

    def __init__(self):
        self.current_process: Optional[subprocess.Popen] = None
        self.sd_process: Optional[subprocess.Popen] = None
        self.server_port: int = 8080
        self.is_running: bool = False
        self.is_ready: bool = False
        self.is_generating_image: bool = False
        self.loaded_model_path: Optional[str] = None
        self.loaded_ngl: int = -1
        self.has_llama_cpp: bool = False
        self.recent_logs: List[str] = []
        self._cancel_stream_event = threading.Event()
        self._local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._lock = threading.Lock()
        self._check_backends()

    @staticmethod
    def _pick_free_port(preferred_port: int = 8080) -> int:
        """Return preferred_port if available on 127.0.0.1, else pick an ephemeral free port."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", preferred_port))
                return preferred_port
            except OSError:
                pass
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def cancel_stream(self):
        """Signal any active streaming completion to stop."""
        self._cancel_stream_event.set()

    def _check_backends(self):
        try:
            import llama_cpp
            self.has_llama_cpp = True
        except ImportError:
            self.has_llama_cpp = False

    def get_gpu_info(self) -> Dict[str, Any]:
        sd_cli = self.find_sd_cli()
        return {
            "cuda_available": CUDA_AVAILABLE,
            "device_name": CUDA_DEVICE_NAME,
            "vram_gb": CUDA_VRAM_GB,
            "has_llama_cpp_module": self.has_llama_cpp,
            "has_sd_cli": bool(sd_cli),
            "sd_cli_path": sd_cli,
        }

    @staticmethod
    def _subprocess_kwargs() -> Dict[str, Any]:
        if sys.platform == "win32":
            return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
        return {}

    def _find_binary(self, names: List[str]) -> Optional[str]:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        expanded_names: List[str] = []
        for name in names:
            expanded_names.append(name)
            if sys.platform == "win32" and not name.lower().endswith(".exe"):
                expanded_names.insert(-1, f"{name}.exe")

        paths_to_check = [
            os.path.join(base_dir, "bin"),
            os.path.join(os.path.dirname(sys.executable), "bin"),
            os.path.dirname(sys.executable),
        ]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            paths_to_check.insert(0, os.path.join(meipass, "bin"))

        if sys.platform == "win32":
            local_app = os.environ.get("LOCALAPPDATA", "")
            if local_app:
                gguf_bin = os.path.join(local_app, "GGUFpanel", "bin")
                paths_to_check.extend([
                    os.path.join(gguf_bin, "llama"),
                    os.path.join(gguf_bin, "sd"),
                    gguf_bin,
                ])
            paths_to_check.extend([
                os.path.expanduser("~/scoop/shims"),
                r"C:\llama.cpp",
                r"C:\stable-diffusion.cpp",
            ])

        paths_to_check.extend([
            os.path.expanduser("~/.local/bin"),
            os.path.expanduser("~/.local/share/stable-diffusion.cpp/build/bin"),
            "/usr/local/bin",
            "/usr/bin",
        ])
        paths_to_check.extend(os.environ.get("PATH", "").split(os.path.pathsep))

        for p in paths_to_check:
            if not p:
                continue
            for binary in expanded_names:
                cand = os.path.join(p, binary)
                if os.path.isfile(cand) and os.access(cand, os.X_OK):
                    return cand
        return None

    def find_llama_server(self) -> Optional[str]:
        return self._find_binary(["llama-server"])

    def find_sd_cli(self) -> Optional[str]:
        return self._find_binary(["sd-cli", "sd"])

    @staticmethod
    def validate_http_endpoint(endpoint: str) -> str:
        """Ensure inference endpoint uses strictly http:// or https:// with a valid host."""
        if not endpoint or not isinstance(endpoint, str) or "\x00" in endpoint:
            raise ValueError("Invalid server endpoint URL.")
        if any(ch in endpoint for ch in ("\r", "\n", " ")):
            raise ValueError("Control characters or whitespace in endpoint URL.")
        parsed = urllib.parse.urlparse(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Unsupported or unsafe endpoint URL scheme: {endpoint}")
        return endpoint

    @staticmethod
    def _normalize_safe_path(path: str, label: str = "file path") -> str:
        if not path or not isinstance(path, str):
            raise ValueError(f"Empty or invalid {label}.")
        if "\x00" in path:
            raise ValueError(f"Null byte in {label}.")
        return os.path.abspath(path)

    def start_llama_server(
        self,
        model_path: str,
        n_gpu_layers: int = 33,
        context_size: int = 8192,
        port: int = 8080,
        on_log: Optional[Callable[[str], None]] = None,
        on_ready: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Starts a local llama-server process with GPU offloading."""
        abs_model_path = self._normalize_safe_path(model_path, "model path")
        if not os.path.exists(abs_model_path):
            raise FileNotFoundError(f"Model file not found: {abs_model_path}")
        st = os.stat(abs_model_path)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Model path is not a regular file: {abs_model_path}")
        port_int = int(port)
        if not (1024 <= port_int <= 65535):
            raise ValueError(f"Invalid server port: {port_int}")
        ngl_int = max(0, min(512, int(n_gpu_layers)))
        ctx_int = max(128, min(1048576, int(context_size)))

        with self._lock:
            if (
                self.is_running
                and self.current_process
                and self.current_process.poll() is None
                and self.loaded_model_path == abs_model_path
                and self.loaded_ngl == ngl_int
            ):
                return True

            self.stop_server()
            self.loaded_model_path = abs_model_path
            self.loaded_ngl = ngl_int
            self.server_port = self._pick_free_port(port_int)
            self.is_ready = False
            self.recent_logs = []

            binary = self.find_llama_server()
            if not binary:
                if on_log:
                    on_log("Backend Note: 'llama-server' binary not found in PATH.\n")
                return False

            cmd = [
                binary,
                "-m", abs_model_path,
                "-ngl", str(ngl_int),
                "-c", str(ctx_int),
                "--port", str(self.server_port),
                "--host", "127.0.0.1",
            ]

            try:
                self.current_process = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    cwd=os.path.dirname(os.path.abspath(binary)),
                    **self._subprocess_kwargs(),
                )
                self.is_running = True

                proc = self.current_process

                def monitor():
                    try:
                        if not proc.stdout:
                            return
                        for line in proc.stdout:
                            clean = line.rstrip("\r\n")
                            if clean:
                                self.recent_logs.append(clean)
                                if len(self.recent_logs) > 80:
                                    del self.recent_logs[:-80]
                            if on_log:
                                try:
                                    on_log(line)
                                except Exception:
                                    pass
                            low = line.lower()
                            if (
                                "http server listening" in low
                                or "server is listening" in low
                                or "listening on http://" in low
                                or "all slots are idle" in low
                            ):
                                if self.current_process == proc:
                                    self.is_ready = True
                                if on_ready:
                                    try:
                                        on_ready()
                                    except Exception:
                                        pass
                    except Exception:
                        pass
                    finally:
                        if proc.poll() is not None and self.current_process == proc:
                            self.is_running = False
                            self.is_ready = False

                threading.Thread(target=monitor, daemon=True).start()
                return True
            except Exception as e:
                if on_log:
                    on_log(f"Failed to start server: {e}\n")
                return False

    def wait_until_ready(self, timeout: float = 45.0, proc: Optional[subprocess.Popen] = None) -> bool:
        """Polls /health on the local llama-server until model finishes loading into GPU VRAM."""
        target_proc = proc or self.current_process
        port = self.server_port
        health_url = f"http://127.0.0.1:{port}/health"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if target_proc is not None:
                if self.current_process != target_proc or target_proc.poll() is not None:
                    return False
            elif self.current_process and self.current_process.poll() is not None:
                return False
            try:
                req = urllib.request.Request(health_url, method="GET")
                with self._local_opener.open(req, timeout=2.0) as resp:
                    if resp.status == 200:
                        if target_proc is None or self.current_process == target_proc:
                            self.is_ready = True
                            return True
                        return False
            except urllib.error.HTTPError as e:
                # 503 means llama-server is alive and currently loading model weights into VRAM
                if e.code == 503:
                    time.sleep(0.35)
                    continue
            except Exception:
                pass
            time.sleep(0.35)
        return False

    def stop_server(self):
        proc = self.current_process
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1)
                except Exception:
                    pass
        if proc and proc.stdout:
            try:
                proc.stdout.close()
            except Exception:
                pass
        self.current_process = None
        self.is_running = False
        self.is_ready = False

    def stream_completion(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful, capable AI assistant.",
        history: Optional[List[Dict[str, Any]]] = None,
        context_block: str = "",
        image_data_urls: Optional[List[str]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model_path: Optional[str] = None,
        n_gpu_layers: int = 33,
        server_url: Optional[str] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        on_done: Optional[Callable[[str], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ):
        """Streams completion from local OpenAI-compatible endpoint, auto-starting and waiting for readiness."""
        if server_url:
            self.validate_http_endpoint(server_url)
        self._cancel_stream_event.clear()

        def run_request():
            try:
                if model_path and model_path.lower().endswith(".gguf"):
                    abs_model = os.path.abspath(model_path)
                    need_start = (
                        not self.is_running
                        or not self.current_process
                        or self.current_process.poll() is not None
                        or self.loaded_model_path != abs_model
                        or self.loaded_ngl != int(n_gpu_layers)
                    )
                    if need_start:
                        if on_status:
                            on_status(f"GPU: Loading model weights onto {CUDA_DEVICE_NAME}...")
                        started = self.start_llama_server(
                            model_path=abs_model,
                            n_gpu_layers=n_gpu_layers,
                            port=self.server_port,
                        )
                        if not started:
                            if on_error:
                                on_error("Unable to start local llama-server binary.")
                            return

                    active_proc = self.current_process
                    if not self.is_ready:
                        if on_status:
                            on_status(f"GPU: Loading model weights onto {CUDA_DEVICE_NAME}...")
                        if not self.wait_until_ready(timeout=60.0, proc=active_proc):
                            tail = "\n".join(self.recent_logs[-12:])
                            if active_proc and active_proc.poll() is not None:
                                msg = f"llama-server exited early (code {active_proc.returncode})."
                            else:
                                msg = "Timed out waiting for llama-server to finish loading model weights."
                            if tail:
                                msg = f"{msg}\n\n{tail}"
                            if on_error:
                                on_error(msg)
                            return

                    if on_status:
                        on_status(f"GPU: Active ({CUDA_DEVICE_NAME})")

                raw_endpoint = server_url or f"http://127.0.0.1:{self.server_port}/v1/chat/completions"
                endpoint = self.validate_http_endpoint(raw_endpoint)

                effective_user_text = prompt
                if context_block:
                    effective_user_text = (
                        f"Use the following loaded context files to answer the user's request:\n\n"
                        f"{context_block}\n\n"
                        f"User Request:\n{prompt}"
                    )

                messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
                if history:
                    messages.extend(history)

                if image_data_urls:
                    content_parts: List[Dict[str, Any]] = [{"type": "text", "text": effective_user_text}]
                    for url in image_data_urls:
                        content_parts.append({"type": "image_url", "image_url": {"url": url}})
                    messages.append({"role": "user", "content": content_parts})
                else:
                    messages.append({"role": "user", "content": effective_user_text})

                payload = {
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": True,
                }

                req = urllib.request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )

                opener = self._local_opener if not server_url else urllib.request.build_opener()
                full_reply: List[str] = []
                reasoning_reply: List[str] = []
                in_reasoning = False

                with opener.open(req, timeout=180) as resp:
                    for line in resp:
                        if self._cancel_stream_event.is_set():
                            break
                        decoded = line.decode("utf-8", errors="replace").strip()
                        if decoded.startswith("data:"):
                            data_str = decoded[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                data = json.loads(data_str)
                                choices = data.get("choices", [])
                                if choices:
                                    delta = choices[0].get("delta", {})
                                    reasoning = delta.get("reasoning_content") or ""
                                    content = delta.get("content") or ""
                                    if reasoning:
                                        if not in_reasoning:
                                            in_reasoning = True
                                            if on_token:
                                                on_token("💭 Thinking:\n")
                                        reasoning_reply.append(reasoning)
                                        if on_token:
                                            on_token(reasoning)
                                    if content:
                                        if in_reasoning:
                                            in_reasoning = False
                                            if on_token:
                                                on_token("\n\n---\n\n")
                                        full_reply.append(content)
                                        if on_token:
                                            on_token(content)
                            except json.JSONDecodeError:
                                pass

                final_text = "".join(full_reply).strip() or "".join(reasoning_reply).strip()
                if on_done:
                    on_done(final_text)
            except urllib.error.URLError as e:
                if on_error:
                    on_error(f"Connection error: {e.reason}")
            except Exception as e:
                if on_error:
                    on_error(f"Inference error: {e}")

        threading.Thread(target=run_request, daemon=True).start()

    def stop_image_generation(self):
        proc = self.sd_process
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1)
                except Exception:
                    pass
        if proc and proc.stdout:
            try:
                proc.stdout.close()
            except Exception:
                pass
        self.sd_process = None
        self.is_generating_image = False

    def stop_all(self):
        self.stop_server()
        self.stop_image_generation()

    def build_sd_command(
        self,
        sd_cli_path: str,
        model_path: str,
        profile_id: str,
        prompt: str,
        output_path: str,
        components: Optional[Dict[str, str]] = None,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        steps: int = 20,
        cfg_scale: float = 1.0,
        sampler: str = "euler",
        seed: int = -1,
        clip_on_cpu: bool = False,
        offload_to_cpu: bool = False,
        vae_tiling: bool = False,
        flash_attn: bool = True,
        sigmas: str = "",
        flow_shift: Optional[float] = None,
        ref_images: Optional[List[str]] = None,
        init_image: str = "",
        strength: float = 0.75,
    ) -> List[str]:
        """Constructs an sd-cli command line tailored to the diffusion model profile."""
        if "\x00" in str(prompt) or "\x00" in str(negative_prompt):
            raise ValueError("Null byte in image prompt.")
        safe_sd_cli = self._normalize_safe_path(sd_cli_path, "sd-cli binary path")
        safe_model = self._normalize_safe_path(model_path, "diffusion model path")
        safe_output = self._normalize_safe_path(output_path, "output image path")

        profile = IMAGE_PROFILES.get(profile_id)
        model_flag = profile.model_flag if profile else "--diffusion-model"
        comps = components or {}

        cmd = [safe_sd_cli, model_flag, safe_model]

        allowed_comp_keys = (
            set(profile.required_components) | set(profile.optional_components)
            if profile
            else None
        )
        comp_flags = [
            ("vae", "--vae"),
            ("llm", "--llm"),
            ("llm_vision", "--llm_vision"),
            ("clip_l", "--clip_l"),
            ("clip_g", "--clip_g"),
            ("t5xxl", "--t5xxl"),
        ]
        for key, flag in comp_flags:
            if allowed_comp_keys is not None and key not in allowed_comp_keys:
                continue
            val = (comps.get(key) or "").strip()
            if val:
                safe_comp = self._normalize_safe_path(val, f"{key} component path")
                cmd.extend([flag, safe_comp])

        cmd.extend(["-p", prompt])
        if negative_prompt and negative_prompt.strip():
            cmd.extend(["-n", negative_prompt.strip()])

        safe_w = max(64, min(4096, int(width)))
        safe_h = max(64, min(4096, int(height)))
        safe_steps = max(1, min(500, int(steps)))
        safe_sampler = sampler.strip() if (sampler and re.match(r"^[A-Za-z0-9_+.-]+$", sampler.strip())) else "euler"

        cmd.extend([
            "-W", str(safe_w),
            "-H", str(safe_h),
            "--steps", str(safe_steps),
            "--cfg-scale", f"{float(cfg_scale):.2f}",
            "--sampling-method", safe_sampler,
            "-s", str(int(seed)),
            "-o", safe_output,
        ])

        if sigmas:
            if "\x00" in sigmas:
                raise ValueError("Null byte in sigmas argument.")
            cmd.extend(["--sigmas", sigmas])
        if flow_shift is not None:
            cmd.extend(["--flow-shift", str(float(flow_shift))])

        if clip_on_cpu:
            cmd.extend(["--backend", "te=cpu"])
        if offload_to_cpu:
            cmd.append("--offload-to-cpu")
        if vae_tiling:
            cmd.append("--vae-tiling")
        if flash_attn:
            cmd.extend(["--flash-attn", "on"])

        if ref_images and profile and profile.supports_reference_edit:
            for rpath in ref_images:
                if rpath:
                    safe_ref = self._normalize_safe_path(rpath, "reference image path")
                    if os.path.isfile(safe_ref):
                        cmd.extend(["-r", safe_ref])
        elif init_image:
            safe_init = self._normalize_safe_path(init_image, "init image path")
            if os.path.isfile(safe_init):
                safe_strength = max(0.0, min(1.0, float(strength)))
                cmd.extend(["-i", safe_init, "--strength", f"{safe_strength:.2f}"])

        cmd.append("-v")
        return cmd

    def generate_image(
        self,
        model_path: str,
        profile_id: str,
        prompt: str,
        output_path: str,
        components: Optional[Dict[str, str]] = None,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        steps: int = 20,
        cfg_scale: float = 1.0,
        sampler: str = "euler",
        seed: int = -1,
        clip_on_cpu: bool = False,
        offload_to_cpu: bool = False,
        vae_tiling: bool = False,
        flash_attn: bool = True,
        sigmas: str = "",
        flow_shift: Optional[float] = None,
        ref_images: Optional[List[str]] = None,
        init_image: str = "",
        strength: float = 0.75,
        on_status: Optional[Callable[[str], None]] = None,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_done: Optional[Callable[[str, float, str], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ):
        """Runs stable-diffusion.cpp (sd-cli) in a background thread and streams progress."""

        def run_sd():
            sd_cli = self.find_sd_cli()
            if not sd_cli:
                if on_error:
                    on_error(
                        "The 'sd-cli' binary (stable-diffusion.cpp) was not found in PATH or GGUFpanel/bin."
                    )
                return

            # Free GPU VRAM held by llama-server before running diffusion inference
            if self.is_running:
                if on_status:
                    on_status("GPU: Releasing LLM VRAM for diffusion...")
                self.stop_server()

            self.stop_image_generation()

            out_dir = os.path.dirname(os.path.abspath(output_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)

            cmd = self.build_sd_command(
                sd_cli_path=sd_cli,
                model_path=model_path,
                profile_id=profile_id,
                prompt=prompt,
                output_path=output_path,
                components=components,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                steps=steps,
                cfg_scale=cfg_scale,
                sampler=sampler,
                seed=seed,
                clip_on_cpu=clip_on_cpu,
                offload_to_cpu=offload_to_cpu,
                vae_tiling=vae_tiling,
                flash_attn=flash_attn,
                sigmas=sigmas,
                flow_shift=flow_shift,
                ref_images=ref_images,
                init_image=init_image,
                strength=strength,
            )

            t0 = time.time()
            logs: List[str] = []
            step_re = re.compile(r"(\d+)\s*/\s*(\d+)")
            if on_status:
                on_status(f"GPU: Generating image ({profile_id})...")

            try:
                self.is_generating_image = True
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    cwd=os.path.dirname(os.path.abspath(sd_cli)),
                    **self._subprocess_kwargs(),
                )
                self.sd_process = proc

                if proc.stdout:
                    for raw_line in proc.stdout:
                        line = raw_line.rstrip("\r\n")
                        if line:
                            logs.append(line)
                            if on_log:
                                on_log(line)
                            m = step_re.search(line)
                            if m:
                                cur_s, tot_s = int(m.group(1)), int(m.group(2))
                                if tot_s > 0 and cur_s <= tot_s:
                                    if on_progress:
                                        on_progress(cur_s, tot_s, line)
                                    if on_status:
                                        on_status(f"GPU: Sampling step {cur_s}/{tot_s}...")

                rc = proc.wait()
                elapsed = time.time() - t0
                self.is_generating_image = False
                if self.sd_process == proc:
                    self.sd_process = None

                if rc == 0 and os.path.isfile(output_path):
                    if on_status:
                        on_status(f"GPU: Generated in {elapsed:.1f}s ({CUDA_DEVICE_NAME})")
                    if on_done:
                        on_done(output_path, elapsed, "\n".join(logs[-40:]))
                else:
                    tail = "\n".join(logs[-15:]) if logs else "No output from sd-cli."
                    if on_error:
                        on_error(f"sd-cli exited with code {rc}.\n\n{tail}")
            except Exception as e:
                self.is_generating_image = False
                if on_error:
                    on_error(f"Image generation error: {e}")

        threading.Thread(target=run_sd, daemon=True).start()
