#!/usr/bin/env python3
"""
Image Watermark Batch Processor - Tkinter Desktop Application
Processes images recursively from a folder and adds a watermark.
Uses pathlib for cross-platform paths and threading to keep UI responsive.
"""

import json
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import threading
from typing import Optional
from urllib.request import urlretrieve

# Config file: saved watermark path and settings
CONFIG_FILENAME = "watermark_config.json"
# YOLOv8 license plate model (Hugging Face) - downloaded on first use
PLATE_MODEL_URL = "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt"

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# --- Constants ---
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_WATERMARK_SCALE = 0.40  # 40% of image width (default in Settings)
DEFAULT_OPACITY = 0.7
DEFAULT_QUALITY = 95  # JPEG quality when preserving quality
WATERMARK_POSITIONS = ("center", "top-left", "top-right", "bottom-left", "bottom-right")
DEFAULT_POSITION = "center"


def get_config_path() -> Path:
    """Config file lives next to the .exe (when built) or next to the script."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent / CONFIG_FILENAME
    return Path(__file__).resolve().parent / CONFIG_FILENAME


def load_config() -> dict:
    """Load full config (watermark path, position, size, opacity, blur plate)."""
    try:
        path = get_config_path()
        if not path.is_file():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def load_saved_watermark() -> Optional[Path]:
    """Load saved watermark path from config. Returns Path if file exists, else None."""
    data = load_config()
    wp = data.get("watermark_path")
    if not wp:
        return None
    p = Path(wp)
    return p if p.is_file() else None


def save_config(
    watermark_path: Optional[Path] = None,
    position: Optional[str] = None,
    scale: Optional[float] = None,
    opacity: Optional[float] = None,
    blur_plate: Optional[bool] = None,
) -> None:
    """Save config. Pass only keys you want to update; others are preserved."""
    try:
        path = get_config_path()
        data = load_config()
        if watermark_path is not None:
            data["watermark_path"] = str(watermark_path.resolve())
        if position is not None:
            data["watermark_position"] = position
        if scale is not None:
            data["watermark_scale"] = scale
        if opacity is not None:
            data["watermark_opacity"] = opacity
        if blur_plate is not None:
            data["blur_license_plate"] = blur_plate
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def save_watermark_path(watermark_path: Path) -> None:
    """Save watermark path to config (keeps other settings)."""
    save_config(watermark_path=watermark_path)


def select_folder() -> Optional[Path]:
    """Open folder picker and return selected path, or None if cancelled."""
    root = tk._default_root
    if not root:
        return None
    path = filedialog.askdirectory(title="Select folder with images")
    return Path(path) if path else None


def select_watermark() -> Optional[Path]:
    """Open file picker for watermark PNG and return path, or None if cancelled."""
    root = tk._default_root
    if not root:
        return None
    path = filedialog.askopenfilename(
        title="Select watermark image (PNG with transparency)",
        filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
    )
    return Path(path) if path else None


def collect_image_paths(root_folder: Path) -> list[tuple[Path, Path]]:
    """
    Recursively collect (absolute_path, relative_path_from_root) for all supported images.
    relative_path is used to mirror structure in output.
    """
    root_folder = root_folder.resolve()
    pairs: list[tuple[Path, Path]] = []
    for p in root_folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                rel = p.relative_to(root_folder)
                pairs.append((p, rel))
            except ValueError:
                continue
    return pairs


def create_output_structure(
    input_root: Path,
    output_base: Path,
    relative_paths: set[Path],
) -> None:
    """
    Create output folder structure mirroring input.
    relative_paths: set of Paths that are directories (parent of each file).
    """
    for rel in relative_paths:
        (output_base / rel).mkdir(parents=True, exist_ok=True)


def get_plate_model_path() -> Path:
    """Path where the YOLO license plate model is (or will be) cached."""
    base = get_config_path().parent
    return base / "plate_detector_yolov8.pt"


def ensure_plate_model() -> Optional[Path]:
    """Download plate model if missing. Returns path to .pt file or None if failed."""
    path = get_plate_model_path()
    if path.is_file():
        return path
    if not YOLO_AVAILABLE:
        return None
    try:
        urlretrieve(PLATE_MODEL_URL, path)
        return path if path.is_file() else None
    except Exception:
        return None


def _blur_boxes_cv2(img_np: "np.ndarray", boxes: list[tuple[int, int, int, int]]) -> "np.ndarray":
    """Blur regions in img_np given list of (x1, y1, x2, y2) in pixel coords. Strong blur for privacy."""
    if not CV2_AVAILABLE or not boxes:
        return img_np
    result = img_np.copy()
    h_img, w_img = result.shape[:2]
    for (x1, y1, x2, y2) in boxes:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        roi = result[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        # Large kernel = stronger blur (use most of ROI size, min 25, max 99, odd)
        side = min(roi.shape[0], roi.shape[1])
        k = min(99, max(25, int(side * 0.85)))
        if k % 2 == 0:
            k += 1
        blurred = cv2.GaussianBlur(roi, (k, k), 0)
        # Second pass for extra intensity
        blurred = cv2.GaussianBlur(blurred, (k, k), 0)
        result[y1:y2, x1:x2] = blurred
    return result


def _detect_plates_yolo(pil_img: "Image.Image", model_path: Path) -> "Image.Image":
    """Run YOLO license plate detection and blur detected regions. Returns new PIL Image."""
    if not YOLO_AVAILABLE or not CV2_AVAILABLE:
        return pil_img.copy()
    try:
        model = YOLO(str(model_path))
        img_np = np.array(pil_img)
        if len(img_np.shape) == 2:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
        # YOLO expects BGR for cv2-style, but we have RGB from PIL; ultralytics accepts numpy RGB
        results = model(img_np, conf=0.25, verbose=False)
        boxes: list[tuple[int, int, int, int]] = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                xyxy = box.xyxy[0]
                x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                # Slight padding
                w, h = x2 - x1, y2 - y1
                pad_w = max(2, w // 10)
                pad_h = max(2, h // 10)
                x1 = max(0, x1 - pad_w)
                y1 = max(0, y1 - pad_h)
                x2 = min(img_np.shape[1], x2 + pad_w)
                y2 = min(img_np.shape[0], y2 + pad_h)
                boxes.append((x1, y1, x2, y2))
        if not boxes:
            return pil_img.copy()
        blurred = _blur_boxes_cv2(img_np, boxes)
        return Image.fromarray(blurred)
    except Exception:
        return pil_img.copy()


def _watermark_xy(position: str, iw: int, ih: int, ww: int, wh: int, padding: int) -> tuple[int, int]:
    """Return (x, y) for watermark placement. position: center, top-left, top-right, bottom-left, bottom-right."""
    if position == "center":
        return ((iw - ww) // 2, (ih - wh) // 2)
    if position == "top-left":
        return (padding, padding)
    if position == "top-right":
        return (iw - ww - padding, padding)
    if position == "bottom-left":
        return (padding, ih - wh - padding)
    if position == "bottom-right":
        return (iw - ww - padding, ih - wh - padding)
    # default center
    return ((iw - ww) // 2, (ih - wh) // 2)


def detect_and_blur_plates(pil_img: "Image.Image") -> "Image.Image":
    """
    Detect license plate regions and blur them.
    Uses YOLOv8 ML model if available (downloaded on first use); otherwise OpenCV contour method.
    Returns a new PIL Image with plates blurred.
    """
    # Prefer ML model (YOLOv8) for accurate detection
    if YOLO_AVAILABLE:
        model_path = ensure_plate_model()
        if model_path is not None:
            out = _detect_plates_yolo(pil_img, model_path)
            if out is not None:
                return out
    # Fallback: OpenCV contour-based detection
    if not CV2_AVAILABLE:
        return pil_img.copy()
    try:
        img_np = np.array(pil_img)
        if len(img_np.shape) == 2:
            gray = img_np
        else:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        h_img, w_img = img_np.shape[:2]
        result = img_np.copy()
        min_area = (w_img * h_img) * 0.0015
        max_area = (w_img * h_img) * 0.3
        seen_boxes: list[tuple[int, int, int, int]] = []

        def try_edges(low: int, high: int, ksize: tuple[int, int]) -> None:
            edges = cv2.Canny(gray, low, high)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, ksize)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area or area > max_area:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if w < 20 or h < 8:
                    continue
                aspect = w / float(h) if h > 0 else 0
                if aspect < 1.5 or aspect > 6.5:
                    continue
                # Avoid duplicate overlapping boxes
                if any(abs(x - ax) < 30 and abs(y - ay) < 30 for (ax, ay, aw, ah) in seen_boxes):
                    continue
                seen_boxes.append((x, y, w, h))
                pad_w = max(4, int(w * 0.15))
                pad_h = max(4, int(h * 0.2))
                x1 = max(0, x - pad_w)
                y1 = max(0, y - pad_h)
                x2 = min(w_img, x + w + pad_w)
                y2 = min(h_img, y + h + pad_h)
                roi = result[y1:y2, x1:x2]
                if roi.size == 0:
                    continue
                # Strong blur: large kernel (most of ROI), min 25, odd; then blur twice
                side = min(roi.shape[0], roi.shape[1])
                k = min(99, max(25, int(side * 0.85)))
                if k % 2 == 0:
                    k += 1
                blurred = cv2.GaussianBlur(roi, (k, k), 0)
                blurred = cv2.GaussianBlur(blurred, (k, k), 0)
                result[y1:y2, x1:x2] = blurred

        try_edges(30, 200, (17, 5))
        try_edges(50, 150, (15, 3))
        return Image.fromarray(result)
    except Exception:
        return pil_img.copy()


def add_watermark(
    image_path: Path,
    watermark_path: Path,
    output_path: Path,
    scale: float = DEFAULT_WATERMARK_SCALE,
    opacity: float = DEFAULT_OPACITY,
    preserve_quality: bool = True,
    position: str = DEFAULT_POSITION,
    source_image: Optional["Image.Image"] = None,
) -> Optional[str]:
    """
    Add watermark to one image and save to output_path.
    source_image: optional pre-processed PIL Image (e.g. after plate blur). If None, load from image_path.
    Returns None on success, or error message string on failure.
    """
    if Image is None:
        return "Pillow (PIL) is not installed. Run: pip install Pillow"

    try:
        if source_image is not None:
            img = source_image.convert("RGBA")
        else:
            img = Image.open(image_path).convert("RGBA")
    except Exception as e:
        return f"Could not open image: {e}"

    try:
        wm = Image.open(watermark_path).convert("RGBA")
    except Exception as e:
        return f"Could not open watermark: {e}"

    iw, ih = img.size
    ww, wh = wm.size

    # Scale watermark relative to image width
    new_ww = max(1, int(iw * scale))
    ratio = new_ww / ww
    new_wh = max(1, int(wh * ratio))
    wm_resized = wm.resize((new_ww, new_wh), Image.Resampling.LANCZOS)

    # Apply opacity
    if opacity < 1.0:
        alpha = wm_resized.split()[3]
        alpha = alpha.point(lambda x: int(x * opacity))
        wm_resized.putalpha(alpha)

    padding = max(2, int(min(iw, ih) * 0.01))
    x, y = _watermark_xy(position, iw, ih, wm_resized.width, wm_resized.height, padding)

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    overlay.paste(wm_resized, (x, y), wm_resized)

    # Composite and convert back to RGB for saving (unless PNG)
    combined = Image.alpha_composite(img, overlay)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    ext = output_path.suffix.lower()
    if ext == ".png":
        combined.save(output_path)
    elif ext == ".webp":
        q = DEFAULT_QUALITY if preserve_quality else 85
        combined.convert("RGB").save(output_path, quality=q)
    else:
        quality = DEFAULT_QUALITY if preserve_quality else 85
        combined.convert("RGB").save(output_path, quality=quality, optimize=True)

    return None


def process_images(
    input_folder: Path,
    watermark_path: Path,
    scale: float,
    opacity: float,
    preserve_quality: bool,
    position: str,
    blur_plate: bool,
    progress_callback,
    status_callback,
    done_callback,
) -> None:
    """
    Run in background thread: collect images, create output structure, process each image.
    Callbacks are invoked on the main thread for UI updates.
    """
    def run():
        try:
            pairs = collect_image_paths(input_folder)
            if not pairs:
                status_callback("No images found.")
                done_callback(0, 0, "No images found.")
                return

            # Output: selected_folder/{name}_watermark/ (e.g. car1/car1_watermark/ or cars/cars_watermark/)
            input_resolved = input_folder.resolve()
            folder_name = input_resolved.name
            output_base = input_resolved / f"{folder_name}_watermark"

            # Parent mode: selected folder has only subfolders (car1, car2), no images directly in it.
            # Then output is cars_watermark/car1_watermark/, cars_watermark/car2_watermark/
            first_level_dirs = [p for p in input_resolved.iterdir() if p.is_dir()]
            direct_image_files = [f for f in input_resolved.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS]
            parent_mode = len(first_level_dirs) > 0 and len(direct_image_files) == 0

            total = len(pairs)
            failed = 0
            for i, (abs_path, rel_path) in enumerate(pairs):
                if parent_mode:
                    first = rel_path.parts[0]
                    rest_file = Path(*rel_path.parts[1:])
                    out_path = output_base / f"{first}_watermark" / rest_file
                else:
                    out_path = output_base / rel_path

                source_img = None
                if blur_plate and CV2_AVAILABLE:
                    try:
                        loaded = Image.open(abs_path).convert("RGB")
                        source_img = detect_and_blur_plates(loaded)
                    except Exception:
                        pass
                err = add_watermark(
                    abs_path,
                    watermark_path,
                    out_path,
                    scale=scale,
                    opacity=opacity,
                    preserve_quality=preserve_quality,
                    position=position,
                    source_image=source_img,
                )
                if err:
                    failed += 1
                    status_callback(f"Skip: {abs_path.name} - {err}")

                progress_callback(i + 1, total)
                status_callback(f"Processed {i + 1}/{total}: {abs_path.name}")

            done_callback(total, failed, None if failed == 0 else f"{failed} file(s) had errors.")
        except Exception as e:
            done_callback(0, 0, str(e))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()


def main():
    if Image is None:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Missing dependency", "Please install Pillow: pip install Pillow")
        return

    app = tk.Tk()
    app.title("Image Watermark Batch Processor")
    app.geometry("540x420")
    app.resizable(True, True)

    # State
    selected_folder: Optional[Path] = None
    selected_watermark: Optional[Path] = load_saved_watermark()
    processing = False

    # Load saved settings (used by both tabs)
    cfg = load_config()
    position_var = tk.StringVar(value=cfg.get("watermark_position", DEFAULT_POSITION))
    size_var = tk.StringVar(value=str(int((cfg.get("watermark_scale", DEFAULT_WATERMARK_SCALE) or DEFAULT_WATERMARK_SCALE) * 100)))
    opacity_var = tk.StringVar(value=str(int((cfg.get("watermark_opacity", DEFAULT_OPACITY) or DEFAULT_OPACITY) * 100)))
    blur_plate_var = tk.BooleanVar(value=bool(cfg.get("blur_license_plate", False)))

    # --- Notebook: Process + Settings ---
    notebook = ttk.Notebook(app)
    notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    # ----- Tab 1: Process -----
    process_frame = ttk.Frame(notebook, padding=12)
    notebook.add(process_frame, text=" Process ")

    ttk.Label(process_frame, text="Folder:").grid(row=0, column=0, sticky=tk.W, pady=2)
    folder_var = tk.StringVar(value="No folder selected")
    ttk.Label(process_frame, textvariable=folder_var, foreground="gray").grid(row=0, column=1, sticky=tk.W, padx=(8, 0), pady=2)

    def on_select_folder():
        nonlocal selected_folder
        path = select_folder()
        if path:
            selected_folder = path
            folder_var.set(str(path))

    ttk.Button(process_frame, text="Select Folder", command=on_select_folder).grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(0, 8))

    ttk.Label(process_frame, text="Watermark:").grid(row=2, column=0, sticky=tk.W, pady=2)
    wm_var = tk.StringVar(value=selected_watermark.name if selected_watermark else "No watermark selected")
    ttk.Label(process_frame, textvariable=wm_var, foreground="gray").grid(row=2, column=1, sticky=tk.W, padx=(8, 0), pady=2)

    def on_select_watermark():
        nonlocal selected_watermark
        path = select_watermark()
        if path:
            selected_watermark = path
            wm_var.set(path.name)
            save_watermark_path(path)

    ttk.Button(process_frame, text="Select Watermark Image", command=on_select_watermark).grid(row=3, column=0, columnspan=2, sticky=tk.W, pady=(0, 8))

    ttk.Label(process_frame, text="Watermark position, size & opacity: set in Settings tab.", foreground="gray").grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=2)

    quality_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(process_frame, text="Preserve original image quality (higher file size)", variable=quality_var).grid(row=5, column=0, columnspan=2, sticky=tk.W, pady=4)

    progress_var = tk.DoubleVar(value=0.0)
    ttk.Progressbar(process_frame, variable=progress_var, maximum=100).grid(row=6, column=0, columnspan=2, sticky=tk.EW, pady=(12, 4))
    process_frame.columnconfigure(1, weight=1)

    status_var = tk.StringVar(value="Ready.")
    ttk.Label(process_frame, textvariable=status_var, wraplength=420).grid(row=7, column=0, columnspan=2, sticky=tk.W, pady=4)

    # ----- Tab 2: Settings -----
    settings_frame = ttk.Frame(notebook, padding=12)
    notebook.add(settings_frame, text=" Settings ")

    ttk.Label(settings_frame, text="Watermark position:").grid(row=0, column=0, sticky=tk.W, pady=4)
    position_combo = ttk.Combobox(settings_frame, textvariable=position_var, values=WATERMARK_POSITIONS, state="readonly", width=14)
    position_combo.grid(row=0, column=1, sticky=tk.W, padx=(8, 0), pady=4)

    ttk.Label(settings_frame, text="Watermark size (% of width):").grid(row=1, column=0, sticky=tk.W, pady=4)
    ttk.Entry(settings_frame, textvariable=size_var, width=8).grid(row=1, column=1, sticky=tk.W, padx=(8, 0), pady=4)

    ttk.Label(settings_frame, text="Watermark opacity (%):").grid(row=2, column=0, sticky=tk.W, pady=4)
    ttk.Entry(settings_frame, textvariable=opacity_var, width=8).grid(row=2, column=1, sticky=tk.W, padx=(8, 0), pady=4)

    ttk.Checkbutton(
        settings_frame,
        text="Blur license plates in images (uses YOLOv8 ML model when available)",
        variable=blur_plate_var,
    ).grid(row=3, column=0, columnspan=2, sticky=tk.W, pady=8)
    if not YOLO_AVAILABLE and not CV2_AVAILABLE:
        ttk.Label(settings_frame, text="Install: pip install ultralytics opencv-python (first run downloads ~6MB plate model)", foreground="gray").grid(row=4, column=0, columnspan=2, sticky=tk.W)
    elif not YOLO_AVAILABLE:
        ttk.Label(settings_frame, text="For best accuracy install: pip install ultralytics (uses ML model; first run downloads model)", foreground="gray").grid(row=4, column=0, columnspan=2, sticky=tk.W)
    else:
        ttk.Label(settings_frame, text="Uses YOLOv8 plate detector. First run will download model once (~6 MB).", foreground="gray").grid(row=4, column=0, columnspan=2, sticky=tk.W)

    def on_save_settings():
        try:
            pos = position_var.get().strip() or DEFAULT_POSITION
            if pos not in WATERMARK_POSITIONS:
                pos = DEFAULT_POSITION
            sc = float(size_var.get()) / 100.0
            sc = max(0.05, min(0.5, sc))
            op = float(opacity_var.get()) / 100.0
            op = max(0.1, min(1.0, op))
            save_config(position=pos, scale=sc, opacity=op, blur_plate=blur_plate_var.get())
            messagebox.showinfo("Settings", "Settings saved. They will be used on next processing.")
        except (ValueError, TypeError):
            messagebox.showwarning("Settings", "Invalid size or opacity. Use numbers.")

    ttk.Button(settings_frame, text="Save settings", command=on_save_settings).grid(row=5, column=0, columnspan=2, pady=(16, 0))

    def update_progress(current: int, total: int):
        def _():
            pct = (current / total * 100) if total else 0
            progress_var.set(pct)
            app.update_idletasks()
        app.after(0, _)

    def update_status(text: str):
        def _():
            status_var.set(text)
            app.update_idletasks()
        app.after(0, _)

    def on_done(total: int, failed: int, msg: Optional[str]):
        def _():
            nonlocal processing
            processing = False
            progress_var.set(100)
            if msg:
                status_var.set(f"Done. {total} processed, {msg}")
            else:
                status_var.set(f"Done. {total} image(s) processed successfully.")
            start_btn["state"] = tk.NORMAL
            if msg and failed:
                messagebox.showinfo("Processing complete", f"Processed {total} images. {msg}")
        app.after(0, _)

    def on_start():
        nonlocal processing
        if processing:
            return
        if not selected_folder or not selected_folder.is_dir():
            messagebox.showwarning("No folder", "Please select a folder with images.")
            return
        if not selected_watermark or not selected_watermark.is_file():
            messagebox.showwarning("No watermark", "Please select a watermark image (PNG).")
            return
        try:
            scale = float(size_var.get()) / 100.0
        except (ValueError, TypeError):
            scale = DEFAULT_WATERMARK_SCALE
        scale = max(0.05, min(0.5, scale))
        try:
            opacity = float(opacity_var.get()) / 100.0
        except (ValueError, TypeError):
            opacity = DEFAULT_OPACITY
        opacity = max(0.1, min(1.0, opacity))
        pos = (position_var.get() or "").strip()
        if pos not in WATERMARK_POSITIONS:
            pos = DEFAULT_POSITION
        preserve_quality = quality_var.get()
        progress_var.set(0)
        status_var.set("Processing...")
        start_btn["state"] = tk.DISABLED
        processing = True
        process_images(
            selected_folder,
            selected_watermark,
            scale=scale,
            opacity=opacity,
            preserve_quality=preserve_quality,
            position=pos,
            blur_plate=blur_plate_var.get(),
            progress_callback=update_progress,
            status_callback=update_status,
            done_callback=on_done,
        )

    start_btn = ttk.Button(process_frame, text="Start Processing", command=on_start)
    start_btn.grid(row=8, column=0, columnspan=2, pady=(8, 0))

    app.mainloop()


if __name__ == "__main__":
    main()
