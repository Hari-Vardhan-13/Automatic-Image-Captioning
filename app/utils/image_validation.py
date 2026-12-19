"""Pillow-based uploaded image validation, EXIF orientation, and RGB conversion."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError


ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png", "webp")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB safety limit
MIN_DIMENSION_PX = 16
MAX_DIMENSION_PX = 8192
MAX_TOTAL_PIXELS = 40_000_000


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or integrity validation."""


@dataclass
class ValidatedImage:
    """Validated, EXIF-oriented, RGB-converted image and its file metadata."""

    pil_image: Image.Image
    filename: str
    detected_format: str
    width: int
    height: int
    file_size_bytes: int
    sha256: str

    @property
    def file_size_label(self) -> str:
        if self.file_size_bytes < 1024:
            return f"{self.file_size_bytes} B"
        if self.file_size_bytes < 1024**2:
            return f"{self.file_size_bytes / 1024.0:.1f} KB"
        return f"{self.file_size_bytes / (1024.0**2):.2f} MB"


def validate_uploaded_image(
    uploaded_file: Any,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> ValidatedImage:
    """Validate uploaded bytes via Pillow inspection, EXIF transpose, and RGB conversion.

    Never relies solely on filename extensions; inspects actual decoded image headers
    and pixel readability via ``Image.verify()`` followed by ``Image.load()``.
    """
    if uploaded_file is None:
        raise ImageValidationError("No image file was provided. Please upload a JPG, JPEG, PNG, or WEBP image.")

    filename = str(getattr(uploaded_file, "name", "uploaded_image") or "uploaded_image")
    if hasattr(uploaded_file, "getvalue"):
        raw_bytes = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        raw_bytes = uploaded_file.read()
    elif isinstance(uploaded_file, (bytes, bytearray)):
        raw_bytes = bytes(uploaded_file)
    else:
        raise ImageValidationError("Unsupported uploaded object type.")

    if not raw_bytes:
        raise ImageValidationError(f"Uploaded file '{filename}' is empty (0 bytes).")

    size_bytes = len(raw_bytes)
    if size_bytes > max_bytes:
        raise ImageValidationError(
            f"Uploaded file '{filename}' is {size_bytes / (1024**2):.2f} MB, exceeding the "
            f"{max_bytes / (1024**2):.0f} MB limit."
        )

    # First pass: verify image container integrity without trusting file extension.
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            detected_format = str(probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageValidationError(
            f"File '{filename}' could not be decoded as a valid image ({exc})."
        ) from exc

    if detected_format not in ALLOWED_FORMATS:
        raise ImageValidationError(
            f"Unsupported image format '{detected_format or 'unknown'}' detected in '{filename}'. "
            "Supported formats: JPEG (JPG/JPEG), PNG, and WEBP."
        )

    # Second pass: decode full pixels, normalize EXIF orientation, and convert to RGB.
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            oriented = ImageOps.exif_transpose(img)
            oriented.load()
            width, height = oriented.size
            if width < MIN_DIMENSION_PX or height < MIN_DIMENSION_PX:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) are too small; minimum is "
                    f"{MIN_DIMENSION_PX}x{MIN_DIMENSION_PX} px."
                )
            if width > MAX_DIMENSION_PX or height > MAX_DIMENSION_PX or (width * height) > MAX_TOTAL_PIXELS:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) exceed safe maximum bounds "
                    f"({MAX_DIMENSION_PX}px per side / {MAX_TOTAL_PIXELS:,} total pixels)."
                )
            rgb_image = oriented.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageValidationError(
            f"Corrupted or unreadable pixel data in '{filename}': {exc}"
        ) from exc

    digest = hashlib.sha256(raw_bytes).hexdigest()
    return ValidatedImage(
        pil_image=rgb_image,
        filename=filename,
        detected_format=detected_format,
        width=width,
        height=height,
        file_size_bytes=size_bytes,
        sha256=digest,
    )
