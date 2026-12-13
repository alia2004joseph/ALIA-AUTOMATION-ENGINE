"""Deterministic PDF raster extraction helpers."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def select_likely_drawing_image(
    images: list[dict[str, Any]],
    page_width_pt: float,
    page_height_pt: float,
) -> tuple[int, dict[str, Any]] | None:
    """Select the most likely engineering-drawing raster image on a page."""
    if not images:
        return None
    page_area = max(float(page_width_pt) * float(page_height_pt), 1.0)

    def score(item: tuple[int, dict[str, Any]]) -> float:
        index, image = item
        width_pt = max(float(image.get("x1", 0.0)) - float(image.get("x0", 0.0)), 0.0)
        height_pt = max(float(image.get("bottom", 0.0)) - float(image.get("top", 0.0)), 0.0)
        area_score = (width_pt * height_pt) / page_area
        src_w, src_h = image.get("srcsize") or (0, 0)
        src_score = min(float(src_w) * float(src_h), 25_000_000.0) / 25_000_000.0
        aspect_score = 1.0
        if width_pt > 0 and height_pt > 0 and src_w > 0 and src_h > 0:
            placed_aspect = width_pt / height_pt
            source_aspect = float(src_w) / float(src_h)
            aspect_ratio = placed_aspect / source_aspect
            aspect_score = min(aspect_ratio, 1.0 / aspect_ratio)
        return (area_score * 0.8 + src_score * 0.2) * aspect_score - index * 1e-6

    return max(enumerate(images), key=score, default=None)


def _as_grayscale(pixels: np.ndarray) -> np.ndarray:
    if pixels.ndim == 2:
        return pixels.astype(np.uint8, copy=False)
    if pixels.ndim == 3:
        if pixels.shape[2] == 4:
            rgb = pixels[:, :, :3].astype(np.float32)
            alpha = (pixels[:, :, 3:4].astype(np.float32) / 255.0)
            white = np.full_like(rgb, 255.0)
            rgb = rgb * alpha + white * (1.0 - alpha)
        else:
            rgb = pixels[:, :, :3].astype(np.float32)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        return np.clip(gray, 0.0, 255.0).astype(np.uint8)
    return np.zeros((0, 0), dtype=np.uint8)


def _composite_pil_onto_white(pil_image: Image.Image) -> Image.Image:
    if pil_image.mode in {"RGBA", "LA"} or (
        pil_image.mode == "P" and "transparency" in pil_image.info
    ):
        rgba = pil_image.convert("RGBA")
        try:
            white = Image.new("RGB", rgba.size, (255, 255, 255))
            white.paste(rgba, mask=rgba.split()[3])
            return white
        finally:
            rgba.close()
    return pil_image


def _decode_smask_alpha(
    smask_obj: Any,
    target_width: int,
    target_height: int,
) -> np.ndarray | None:
    if smask_obj is None:
        return None
    if hasattr(smask_obj, "resolve"):
        try:
            smask_obj = smask_obj.resolve()
        except Exception:
            return None
    if not hasattr(smask_obj, "get_data"):
        return None
    try:
        smask_data = smask_obj.get_data()
    except Exception:
        return None
    if not smask_data:
        return None

    attrs = getattr(smask_obj, "attrs", None) or {}
    s_w = int(attrs.get("Width", target_width) or target_width)
    s_h = int(attrs.get("Height", target_height) or target_height)
    s_bits = int(attrs.get("BitsPerComponent", 8) or 8)
    alpha: np.ndarray | None = None
    if s_w > 0 and s_h > 0 and s_bits == 8 and len(smask_data) == s_w * s_h:
        alpha = np.frombuffer(smask_data, dtype=np.uint8).reshape((s_h, s_w)).copy()
    else:
        try:
            pil_mask = Image.open(BytesIO(smask_data))
            try:
                alpha = np.asarray(pil_mask.convert("L"), dtype=np.uint8).copy()
            finally:
                pil_mask.close()
        except Exception:
            return None

    decode = attrs.get("Decode")
    if isinstance(decode, (list, tuple)) and len(decode) >= 2:
        try:
            if float(decode[0]) > float(decode[1]):
                alpha = 255 - alpha
        except (TypeError, ValueError):
            pass

    if alpha.shape != (target_height, target_width):
        resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)
        pil_alpha = Image.fromarray(alpha, mode="L").resize((target_width, target_height), resample)
        try:
            alpha = np.asarray(pil_alpha, dtype=np.uint8).copy()
        finally:
            pil_alpha.close()
    return alpha


def _apply_alpha_to_array(array: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        rgb = np.repeat(array[:, :, np.newaxis], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] >= 3:
        rgb = array[:, :, :3]
    else:
        return array
    return np.concatenate((rgb.astype(np.uint8, copy=False), alpha[:, :, np.newaxis]), axis=2)


def _stream_to_array(image_dict: dict[str, Any]) -> np.ndarray | None:
    stream = image_dict.get("stream")
    if stream is None or not hasattr(stream, "get_data"):
        return None
    attrs = getattr(stream, "attrs", None) or {}
    if attrs.get("Mask") is not None:
        return None
    try:
        decoded = stream.get_data()
    except Exception:
        return None
    if not decoded:
        return None

    src_width, src_height = image_dict.get("srcsize") or (0, 0)
    width = int(src_width) if src_width else int(attrs.get("Width", 0))
    height = int(src_height) if src_height else int(attrs.get("Height", 0))
    if width <= 0 or height <= 0:
        return None

    smask_obj = attrs.get("SMask") if "SMask" in attrs else image_dict.get("smask")
    smask_alpha: np.ndarray | None = None
    if smask_obj is not None:
        smask_alpha = _decode_smask_alpha(smask_obj, width, height)
        if smask_alpha is None:
            return None

    colorspace = image_dict.get("colorspace") or []
    colorspace_text = ",".join(str(token) for token in colorspace).lower()
    if "devicecmyk" in colorspace_text:
        channels = 4
        mode = "CMYK"
    elif "devicergb" in colorspace_text:
        channels = 3
        mode = "RGB"
    else:
        channels = 1
        mode = "L"
    expected = width * height * channels
    bits = int(image_dict.get("bits") or 8)
    if bits == 8 and len(decoded) == expected:
        array = np.frombuffer(decoded, dtype=np.uint8).reshape((height, width, channels))
        if channels == 1:
            base = array.reshape((height, width))
            decode = attrs.get("Decode")
            if isinstance(decode, (list, tuple)) and len(decode) >= 2:
                try:
                    if float(decode[0]) > float(decode[1]):
                        base = 255 - base
                except (TypeError, ValueError):
                    pass
            return _apply_alpha_to_array(base, smask_alpha) if smask_alpha is not None else base
        if mode == "CMYK":
            pil = Image.fromarray(array, mode=mode).convert("RGB")
            try:
                rgb_arr = np.asarray(pil)
            finally:
                pil.close()
            return _apply_alpha_to_array(rgb_arr, smask_alpha) if smask_alpha is not None else rgb_arr
        return _apply_alpha_to_array(array, smask_alpha) if smask_alpha is not None else array
    try:
        pil = Image.open(BytesIO(decoded))
        try:
            rgba_arr = np.asarray(pil.convert("RGBA")).copy()
        finally:
            pil.close()
        if smask_alpha is not None:
            rgba_arr[:, :, 3] = smask_alpha
        return rgba_arr
    except Exception:
        return None


def _render_page_grayscale(
    pdf_path: Path,
    page_index: int,
    dpi: int,
) -> np.ndarray | None:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None
    document = None
    try:
        document = pdfium.PdfDocument(str(pdf_path))
        pdf_page = document[page_index]
        bitmap = None
        pil_image = None
        composited = None
        try:
            bitmap = pdf_page.render(scale=dpi / 72.0)
            pil_image = bitmap.to_pil()
            composited = _composite_pil_onto_white(pil_image)
            return np.asarray(composited.convert("L"))
        finally:
            if composited is not None and composited is not pil_image:
                composited.close()
            if pil_image is not None:
                pil_image.close()
            if bitmap is not None:
                bitmap.close()
            pdf_page.close()
    except Exception:
        return None
    finally:
        if document is not None:
            document.close()


def extract_page_drawing_raster(
    pdf_path: str | Path,
    page: Any,
    page_index: int,
    *,
    dpi: int = 300,
    rendered_gray: np.ndarray | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Extract a likely drawing raster from a PDF page.

    Preferred order:
    1. Decode the selected embedded image stream directly.
    2. Fallback to rendering the page and cropping to selected image bounds.
    3. Fallback to rendering the full page.
    """
    path = Path(pdf_path)
    selection = select_likely_drawing_image(page.images, page.width, page.height)
    if selection is not None:
        image_index, selected = selection
        raw_array = _stream_to_array(selected)
        if raw_array is not None and raw_array.size:
            return _as_grayscale(raw_array), {
                "extraction_method": "embedded-image-stream",
                "fallback_used": False,
                "selected_image_index": image_index,
                "selected_bbox_pt": {
                    "x0": float(selected["x0"]),
                    "top": float(selected["top"]),
                    "x1": float(selected["x1"]),
                    "bottom": float(selected["bottom"]),
                },
            }

        rendered = (
            rendered_gray
            if rendered_gray is not None and rendered_gray.size
            else _render_page_grayscale(path, page_index, dpi)
        )
        if rendered is not None and rendered.size:
            sx = rendered.shape[1] / max(float(page.width), 1.0)
            sy = rendered.shape[0] / max(float(page.height), 1.0)
            left = int(max(round(float(selected["x0"]) * sx), 0))
            top = int(max(round(float(selected["top"]) * sy), 0))
            right = int(min(round(float(selected["x1"]) * sx), rendered.shape[1]))
            bottom = int(min(round(float(selected["bottom"]) * sy), rendered.shape[0]))
            if right - left >= 4 and bottom - top >= 4:
                return rendered[top:bottom, left:right].copy(), {
                    "extraction_method": "embedded-image-render-crop",
                    "fallback_used": True,
                    "fallback_reason": "stream-decode-failed",
                    "selected_image_index": image_index,
                    "selected_bbox_pt": {
                        "x0": float(selected["x0"]),
                        "top": float(selected["top"]),
                        "x1": float(selected["x1"]),
                        "bottom": float(selected["bottom"]),
                    },
                }

    full_page = (
        rendered_gray
        if rendered_gray is not None and rendered_gray.size
        else _render_page_grayscale(path, page_index, dpi)
    )
    if full_page is not None and full_page.size:
        return full_page, {
            "extraction_method": "page-render-fallback",
            "fallback_used": True,
            "fallback_reason": "no-decodable-embedded-image",
        }
    return None, {
        "extraction_method": "unavailable",
        "fallback_used": True,
        "fallback_reason": "no-raster-data",
    }
