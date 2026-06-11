import threading
import time

import psutil
import pynvml


_NVML_LOCK = threading.Lock()
_NVML_READY = False
_NVML_HANDLE = None

_MONITORS = {}
_MONITORS_LOCK = threading.Lock()


def _read_resource_snapshot():
    global _NVML_READY, _NVML_HANDLE

    ram_info = psutil.virtual_memory()
    ram_used_gb = ram_info.used / (1024 ** 3)

    try:
        with _NVML_LOCK:
            if not _NVML_READY:
                pynvml.nvmlInit()
                _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
                _NVML_READY = True

            vram_info = pynvml.nvmlDeviceGetMemoryInfo(_NVML_HANDLE)

        vram_used_gb = vram_info.used / (1024 ** 3)
        return vram_used_gb, ram_used_gb, None

    except Exception as error:
        return 0.0, ram_used_gb, str(error)


class _PeakSampler:
    def __init__(self, label, interval_sec):
        self.label = label
        self.interval_sec = max(0.05, float(interval_sec))
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread = None

        self.started_at = time.perf_counter()
        self.ended_at = self.started_at
        self.sample_count = 0

        self.first_vram_gb = None
        self.min_vram_gb = None
        self.max_vram_gb = None
        self.max_ram_gb = None
        self.last_error = None

    def start(self):
        self._sample_once()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(timeout=2.0)

        self._sample_once()
        return self.stats()

    def _run(self):
        while not self.stop_event.wait(self.interval_sec):
            self._sample_once()

    def _sample_once(self):
        vram_gb, ram_gb, error = _read_resource_snapshot()
        now = time.perf_counter()

        with self.lock:
            self.ended_at = now
            self.sample_count += 1
            self.last_error = error

            if self.first_vram_gb is None:
                self.first_vram_gb = vram_gb

            self.min_vram_gb = (
                vram_gb if self.min_vram_gb is None else min(self.min_vram_gb, vram_gb)
            )
            self.max_vram_gb = (
                vram_gb if self.max_vram_gb is None else max(self.max_vram_gb, vram_gb)
            )
            self.max_ram_gb = (
                ram_gb if self.max_ram_gb is None else max(self.max_ram_gb, ram_gb)
            )

    def stats(self):
        with self.lock:
            baseline = self.first_vram_gb or 0.0
            peak = self.max_vram_gb or 0.0
            minimum = self.min_vram_gb or 0.0
            peak_ram = self.max_ram_gb or 0.0
            elapsed = max(0.0, self.ended_at - self.started_at)
            extra = max(0.0, peak - baseline)

            return {
                "label": self.label,
                "baseline_vram_gb": baseline,
                "min_vram_gb": minimum,
                "peak_vram_gb": peak,
                "extra_vram_gb": extra,
                "peak_ram_gb": peak_ram,
                "elapsed_sec": elapsed,
                "sample_count": self.sample_count,
                "last_error": self.last_error,
            }


class VRAMMonitorNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "any_input": ("*", {}),
            }
        }

    RETURN_TYPES = ("STRING", "FLOAT", "FLOAT")
    RETURN_NAMES = ("text_log", "vram_used_gb", "ram_used_gb")
    FUNCTION = "execute_monitor"
    CATEGORY = "AIGC_Optimization/Monitor"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return time.time()

    def execute_monitor(self, any_input):
        vram_used_gb, ram_used_gb, error = _read_resource_snapshot()

        if error:
            print(f"[VRAMMonitor] GPU read error（GPU读取错误）: {error}")

        log_text = (
            f"[VRAMMonitor] "
            f"VRAM Used={vram_used_gb:.2f}GB（当前显存占用） | "
            f"RAM Used={ram_used_gb:.2f}GB（当前系统内存占用）"
        )

        print(log_text)
        return (log_text, float(vram_used_gb), float(ram_used_gb))


class VRAMPeakMonitorStartLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "label": ("STRING", {"default": "vae_decode"}),
                "interval_sec": (
                    "FLOAT",
                    {"default": 0.2, "min": 0.05, "max": 2.0, "step": 0.05},
                ),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "start_monitor"
    CATEGORY = "AIGC_Optimization/Monitor"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return time.time()

    def start_monitor(self, samples, label, interval_sec):
        label = str(label).strip() or "vae_decode"

        with _MONITORS_LOCK:
            old_sampler = _MONITORS.pop(label, None)
            if old_sampler is not None:
                old_sampler.stop()

            sampler = _PeakSampler(label=label, interval_sec=interval_sec)
            _MONITORS[label] = sampler
            sampler.start()

        print(
            f"[VRAMPeak] started "
            f"label={label}（监控名称） | "
            f"interval={interval_sec:.2f}s（采样间隔）"
        )

        return (samples,)


class VRAMPeakMonitorStopImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "label": ("STRING", {"default": "vae_decode"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "INT")
    RETURN_NAMES = (
        "images",
        "summary",
        "baseline_vram_gb",
        "peak_vram_gb",
        "extra_vram_gb",
        "elapsed_sec",
        "sample_count",
    )

    FUNCTION = "stop_monitor"
    CATEGORY = "AIGC_Optimization/Monitor"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return time.time()

    def stop_monitor(self, images, label):
        label = str(label).strip() or "vae_decode"

        with _MONITORS_LOCK:
            sampler = _MONITORS.pop(label, None)

        if sampler is None:
            vram_gb, ram_gb, error = _read_resource_snapshot()

            summary = (
                f"[VRAMPeak] no active sampler "
                f"label={label}（没有找到正在运行的峰值监控） | "
                f"current_vram={vram_gb:.2f}GB（当前显存占用） | "
                f"current_ram={ram_gb:.2f}GB（当前系统内存占用）"
            )

            if error:
                summary += f" | error={error}（错误信息）"

            print(summary)
            return (images, summary, vram_gb, vram_gb, 0.0, 0.0, 1)

        stats = sampler.stop()

        summary = (
            f"[VRAMPeak] "
            f"label={stats['label']}（监控名称） | "
            f"baseline={stats['baseline_vram_gb']:.2f}GB（开始时显存/基线） | "
            f"peak={stats['peak_vram_gb']:.2f}GB（监控期间最高显存） | "
            f"extra={stats['extra_vram_gb']:.2f}GB（相对基线额外增加的显存） | "
            f"min={stats['min_vram_gb']:.2f}GB（监控期间最低显存） | "
            f"peak_ram={stats['peak_ram_gb']:.2f}GB（最高系统内存占用） | "
            f"elapsed={stats['elapsed_sec']:.2f}s（监控耗时） | "
            f"samples={stats['sample_count']}（采样次数）"
        )

        if stats["last_error"]:
            summary += f" | error={stats['last_error']}（错误信息）"

        print(summary)

        return (
            images,
            summary,
            float(stats["baseline_vram_gb"]),
            float(stats["peak_vram_gb"]),
            float(stats["extra_vram_gb"]),
            float(stats["elapsed_sec"]),
            int(stats["sample_count"]),
        )


NODE_CLASS_MAPPINGS = {
    "VRAMMonitorNode": VRAMMonitorNode,
    "VRAMPeakMonitorStartLatent": VRAMPeakMonitorStartLatent,
    "VRAMPeakMonitorStopImage": VRAMPeakMonitorStopImage,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "VRAMMonitorNode": "显存/内存单点监控",
    "VRAMPeakMonitorStartLatent": "VRAM Peak Monitor Start",
    "VRAMPeakMonitorStopImage": "VRAM Peak Monitor Stop",
}