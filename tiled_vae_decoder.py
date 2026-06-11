import gc
import time

import torch


class LowVRAMTiledVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "tile_size": ("INT", {"default": 64, "min": 16, "max": 256, "step": 8}),
                "overlap": ("INT", {"default": 8, "min": 0, "max": 64, "step": 4}),
                "clear_cache": ("BOOLEAN", {"default": True}),
                "verbose": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "LowVRAM"

    def _log_vram(self, label):
        if not torch.cuda.is_available():
            return
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"[TiledVAE] {label}: allocated={allocated:.2f}GB reserved={reserved:.2f}GB")

    def _clear(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def _feather_mask(self, height, width, fade_top, fade_bottom, fade_left, fade_right):
        mask = torch.ones((height, width, 1), dtype=torch.float32)

        if fade_top > 0:
            ramp = torch.linspace(0.05, 1.0, fade_top).view(fade_top, 1, 1)
            mask[:fade_top, :, :] *= ramp

        if fade_bottom > 0:
            ramp = torch.linspace(1.0, 0.05, fade_bottom).view(fade_bottom, 1, 1)
            mask[-fade_bottom:, :, :] *= ramp

        if fade_left > 0:
            ramp = torch.linspace(0.05, 1.0, fade_left).view(1, fade_left, 1)
            mask[:, :fade_left, :] *= ramp

        if fade_right > 0:
            ramp = torch.linspace(1.0, 0.05, fade_right).view(1, fade_right, 1)
            mask[:, -fade_right:, :] *= ramp

        return mask.unsqueeze(0)

    def decode(self, samples, vae, tile_size=64, overlap=8, clear_cache=True, verbose=True):
        start = time.time()
        latent = samples["samples"]

        if latent.ndim != 4:
            raise ValueError(f"Expected latent shape [B,C,H,W], got {tuple(latent.shape)}")

        batch, channels, latent_h, latent_w = latent.shape
        scale = int(getattr(vae, "downscale_ratio", 8) or 8)

        tile_size = max(16, min(int(tile_size), latent_h, latent_w))
        overlap = max(0, min(int(overlap), tile_size // 2))

        image_h = latent_h * scale
        image_w = latent_w * scale

        canvas = torch.zeros((batch, image_h, image_w, 3), dtype=torch.float32, device="cpu")
        weights = torch.zeros((1, image_h, image_w, 1), dtype=torch.float32, device="cpu")

        if verbose:
            print(f"[TiledVAE] latent shape: {tuple(latent.shape)}")
            print(f"[TiledVAE] output size: {image_w}x{image_h}")
            print(f"[TiledVAE] tile_size={tile_size}, overlap={overlap}, scale={scale}")
            self._log_vram("before tiled decode")

        tile_count = 0

        for y in range(0, latent_h, tile_size):
            core_y0 = y
            core_y1 = min(y + tile_size, latent_h)

            ext_y0 = max(core_y0 - overlap, 0)
            ext_y1 = min(core_y1 + overlap, latent_h)

            for x in range(0, latent_w, tile_size):
                core_x0 = x
                core_x1 = min(x + tile_size, latent_w)

                ext_x0 = max(core_x0 - overlap, 0)
                ext_x1 = min(core_x1 + overlap, latent_w)

                tile_count += 1

                if verbose:
                    print(
                        f"[TiledVAE] tile {tile_count}: "
                        f"latent y={ext_y0}:{ext_y1}, x={ext_x0}:{ext_x1}"
                    )

                tile_latent = latent[:, :, ext_y0:ext_y1, ext_x0:ext_x1]

                with torch.inference_mode():
                    tile_image = vae.decode(tile_latent)

                tile_image = tile_image.detach().float().cpu()

                py0 = ext_y0 * scale
                py1 = ext_y1 * scale
                px0 = ext_x0 * scale
                px1 = ext_x1 * scale

                fade_top = overlap * scale if ext_y0 > 0 else 0
                fade_bottom = overlap * scale if ext_y1 < latent_h else 0
                fade_left = overlap * scale if ext_x0 > 0 else 0
                fade_right = overlap * scale if ext_x1 < latent_w else 0

                mask = self._feather_mask(
                    tile_image.shape[1],
                    tile_image.shape[2],
                    fade_top,
                    fade_bottom,
                    fade_left,
                    fade_right,
                )

                canvas[:, py0:py1, px0:px1, :] += tile_image * mask
                weights[:, py0:py1, px0:px1, :] += mask

                del tile_latent, tile_image, mask

                if clear_cache:
                    self._clear()

        result = canvas / weights.clamp_min(1e-6)
        result = result.clamp(0.0, 1.0)

        if verbose:
            self._log_vram("after tiled decode")
            print(f"[TiledVAE] total tiles: {tile_count}")
            print(f"[TiledVAE] finished in {time.time() - start:.2f}s")

        return (result,)


NODE_CLASS_MAPPINGS = {
    "LowVRAMTiledVAEDecode": LowVRAMTiledVAEDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LowVRAMTiledVAEDecode": "Low VRAM Tiled VAE Decode",
}