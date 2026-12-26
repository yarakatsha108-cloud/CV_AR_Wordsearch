"""T1: capture, display, preprocess, and evaluate word search frames."""

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CAMERA_SIZE = (1280, 720)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FILTERS = ("gaussian", "median", "bilateral")
THRESHOLDS = ("otsu", "adaptive")
TITLE = "Real-Time AR Word Search Solver"


def read_image(path):
    """Decode a color image, including paths with non-ASCII characters."""
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    return cv.imdecode(data, cv.IMREAD_COLOR) if data.size else None


class VideoSource:
    """Read BGR frames from a camera index, video file, or image folder."""

    def __init__(self, source):
        self.capture = None
        self.images = iter(())
        self.fps = 0.0
        self.kind = "camera" if isinstance(source, int) else "video"
        if self.kind == "video":
            source = Path(source)
            if source.is_dir():
                self.kind = "images"
                files = sorted(
                    (path for path in source.iterdir()
                     if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
                    key=lambda path: (path.name.casefold(), path.name),
                )
                if not files:
                    raise ValueError(f"No supported images in {source}")
                self.images = iter(files)
                self.fps = 1.0  # Show each still for one second.
                return
            if not source.is_file():
                raise ValueError(f"Source does not exist: {source}")
            source = str(source)

        self.capture = cv.VideoCapture(source)
        try:
            if not self.capture.isOpened():
                raise ValueError(f"Could not open {self.kind}: {source}")
            if self.kind == "camera":
                width, height = CAMERA_SIZE
                self.capture.set(cv.CAP_PROP_FRAME_WIDTH, width)
                self.capture.set(cv.CAP_PROP_FRAME_HEIGHT, height)
                actual_width = self.capture.get(cv.CAP_PROP_FRAME_WIDTH)
                actual_height = self.capture.get(cv.CAP_PROP_FRAME_HEIGHT)
                print(f"Camera requested {width}x{height}; driver reports "
                      f"{actual_width:.0f}x{actual_height:.0f}.")
            else:
                self.fps = self.capture.get(cv.CAP_PROP_FPS)
                if not math.isfinite(self.fps) or self.fps <= 0:
                    self.fps = 0.0
        except Exception:
            self.release()
            raise

    def read(self):
        """Return a frame or None at EOF, and raise OSError on a read failure."""
        if self.kind == "images":
            for path in self.images:
                try:
                    frame = read_image(path)
                    if frame is not None:
                        return frame
                except (OSError, cv.error) as error:
                    print(f"Skipping {path}: {error}", file=sys.stderr)
                    continue
                print(f"Skipping unreadable image: {path}", file=sys.stderr)
            return None

        success, frame = self.capture.read()
        if success and frame is not None and frame.size:
            return frame
        if self.kind == "camera":
            raise OSError("Camera frame read failed.")
        expected = self.capture.get(cv.CAP_PROP_FRAME_COUNT)
        position = self.capture.get(cv.CAP_PROP_POS_FRAMES)
        if 0 < position < expected:
            raise OSError(f"Video read stopped at frame {position:.0f} of {expected:.0f}.")
        return None

    def release(self):
        if self.capture is not None:
            self.capture.release()


def downscale_frame(frame):
    height, width = frame.shape[:2]
    return cv.resize(frame, (max(1, width // 2), max(1, height // 2)),
                     interpolation=cv.INTER_AREA)


def filter_image(gray, method):
    if method == "gaussian":
        return cv.GaussianBlur(gray, (5, 5), sigmaX=0)
    if method == "median":
        return cv.medianBlur(gray, 5)
    if method == "bilateral":
        return cv.bilateralFilter(gray, 5, sigmaColor=35, sigmaSpace=5)
    raise ValueError(f"Unknown filter: {method}")


def threshold_image(gray, method):
    """Return a mask with bright foreground for the dark printed ink."""
    if method == "otsu":
        return cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]
    if method == "adaptive":
        return cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv.THRESH_BINARY_INV, 31, 7)
    raise ValueError(f"Unknown threshold: {method}")


def timed_call(operation, *args):
    start = perf_counter()
    result = operation(*args)
    return result, (perf_counter() - start) * 1000


def preprocess_frame(original, filter_method="gaussian", threshold_method="adaptive"):
    """Keep the original BGR frame untouched and time each processing stage."""
    small, resize_ms = timed_call(downscale_frame, original)
    gray, gray_ms = timed_call(cv.cvtColor, small, cv.COLOR_BGR2GRAY)
    filtered, filter_ms = timed_call(filter_image, gray, filter_method)
    binary, threshold_ms = timed_call(threshold_image, filtered, threshold_method)
    return {
        "original": original, "downscaled": small, "grayscale": gray,
        "filtered": filtered, "thresholded": binary,
        "times_ms": {"Resize": resize_ms, "Gray": gray_ms,
                     f"Filter ({filter_method})": filter_ms,
                     f"Threshold ({threshold_method})": threshold_ms},
    }


def save_snapshot(frame, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"snapshot_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    success, data = cv.imencode(".png", frame)
    if not success:
        raise OSError("Could not encode snapshot.")
    with path.open("xb") as file:
        file.write(data.tobytes())
    return path


def make_display(processed, fps, status, debug, message):
    """Compose the OpenCV display with labels outside the image content."""
    display = np.full((658, 960, 3), (30, 25, 22), dtype=np.uint8)
    light = (239, 234, 224)
    muted = (184, 176, 161)
    accent = (224, 204, 113)

    def label(value, x, y, scale=0.51, color=light, thickness=1):
        cv.putText(display, value, (x, y), cv.FONT_HERSHEY_SIMPLEX,
                   scale, color, thickness, cv.LINE_AA)

    def panel(frame, x, y, width, height):
        cv.rectangle(display, (x, y), (x + width - 1, y + height - 1),
                     (44, 37, 32), cv.FILLED)
        h, w = frame.shape[:2]
        scale = min(width / w, height / h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        interpolation = cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
        preview = cv.resize(frame, size, interpolation=interpolation)
        if preview.ndim == 2:
            preview = cv.cvtColor(preview, cv.COLOR_GRAY2BGR)
        left, top = x + (width - size[0]) // 2, y + (height - size[1]) // 2
        display[top:top + size[1], left:left + size[0]] = preview

    label(TITLE, 16, 30, 0.77, light, 2)
    label("DEBUG VIEW" if debug else "LIVE VIEW", 810, 28, 0.49, accent)
    cv.line(display, (16, 68), (944, 68), (65, 57, 48), 1)
    fps_text = f"{fps:.1f} FPS" if fps is not None else "-- FPS"
    resolution = "--"
    if processed is not None:
        height, width = processed["original"].shape[:2]
        resolution = f"{width} x {height}"
        if debug:
            tiles = (
                ("original", "Original frame", 16, 82),
                ("grayscale", "Grayscale", 486, 82),
                ("filtered", "Filtered", 16, 321),
                ("thresholded", "Thresholded", 486, 321),
            )
            for key, title, x, y in tiles:
                label(title, x, y + 15, 0.49, muted)
                panel(processed[key], x, y + 23, 458, 208)
        else:
            panel(processed["original"], 16, 80, 928, 472)
        times = "    ".join(f"{stage} {ms:.2f} ms"
                            for stage, ms in processed["times_ms"].items())
        label(times, 16, 579, 0.51, muted)
    label(f"{status}    |    {fps_text}    |    {resolution}", 16, 55, 0.53, accent)
    label(message, 16, 606, 0.50, light)
    cv.line(display, (16, 620), (944, 620), (65, 57, 48), 1)
    label("Q  Quit       P  Pause / Resume       S  Save Original       D  Toggle Debug",
          16, 644, 0.53, muted)
    return display


def run_live(source_arg, filter_method, threshold_method, snapshot_dir, *,
             process=preprocess_frame, render=make_display,
             window_title=TITLE, window_size=(960, 658), on_frame=None, on_reset=None):
    source = VideoSource(source_arg)
    interval = 1 / source.fps if source.fps else 0
    processed = None
    fps = previous_start = None
    fps_samples = []
    paused = debug = False
    failures = 0
    message = ""
    next_frame_time = 0.0
    repaint = True
    window_created = False
    try:
        cv.namedWindow(window_title, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        window_created = True
        cv.resizeWindow(window_title, *window_size)
        while True:
            start = perf_counter()
            if not paused and start >= next_frame_time:
                try:
                    frame = source.read()
                except OSError:
                    failures += 1
                    if source.kind != "camera" or failures >= 3:
                        raise
                    previous_start = fps = None
                    frame = None
                else:
                    failures = 0
                    if frame is None:
                        if processed is None:
                            raise OSError("The source produced no readable frames.")
                        print("End of stream.")
                        break

                if frame is not None:
                    if processed is None:
                        h, w = frame.shape[:2]
                        print(f"Actual first frame: {w}x{h}.")
                        if source.kind == "camera" and (w, h) != CAMERA_SIZE:
                            print("Camera returned a different resolution than requested.")
                    processed = process(frame, filter_method, threshold_method)
                    if previous_start is not None:
                        fps = 1 / (start - previous_start)
                        fps_samples.append(fps)
                    previous_start = start
                    if on_frame is not None:
                        on_frame(processed, fps)
                scheduled = next_frame_time or start
                next_frame_time = (start + 0.04 if failures
                                   else max(start, scheduled + interval))
                repaint = True

            if repaint:
                status = "Paused" if paused else {
                    "camera": "Live camera", "video": "Playing video", "images": "Image sequence",
                }[source.kind]
                if failures and not paused:
                    status = f"Retrying camera ({failures}/3)"
                cv.imshow(window_title, render(processed, fps, status, debug, message))
                repaint = False
            # Poll the window between frames so controls work even on slow image sequences.
            remaining_ms = round((next_frame_time - perf_counter()) * 1000)
            delay = 30 if paused else min(30, max(1, remaining_ms))
            key = cv.waitKey(delay) & 0xFF
            if (key in (ord("q"), ord("Q"))
                    or cv.getWindowProperty(window_title, cv.WND_PROP_VISIBLE) < 1):
                break
            if key in (ord("p"), ord("P")):
                paused = not paused
                previous_start = fps = None
                next_frame_time = 0.0
                repaint = True
            elif key in (ord("d"), ord("D")):
                debug = not debug
                repaint = True
            elif key in (ord("r"), ord("R")) and on_reset is not None:
                processed = on_reset(processed)
                message = "Puzzle reset"
                previous_start = fps = None
                repaint = True
            elif key in (ord("s"), ord("S")) and processed is not None:
                try:
                    path = save_snapshot(processed["original"], snapshot_dir)
                    message = f"Saved original: {path.name}"
                    print(f"Saved {path}")
                except (OSError, cv.error) as error:
                    message = "Snapshot failed. See terminal."
                    print(error, file=sys.stderr)
                previous_start = fps = None
                repaint = True
    finally:
        source.release()
        if window_created:
            cv.destroyAllWindows()
        if fps_samples:
            print(f"Median display FPS: {median(fps_samples):.2f} "
                  f"({len(fps_samples)} active frame intervals).")
        else:
            print("Median display FPS unavailable: fewer than two consecutive active frames.")


def measure_median(operation, *args):
    operation(*args)  # Warm up before timing the same operation 30 times.
    samples = []
    for _ in range(30):
        result, elapsed = timed_call(operation, *args)
        samples.append(elapsed)
    return result, median(samples)


def psnr(reference, candidate):
    difference = reference.astype(np.float64) - candidate
    mse = np.mean(difference ** 2)
    return 10 * math.log10(255 ** 2 / mse) if mse else math.inf


def noise_and_blur_cases(clean, rng):
    """Apply the paired synthetic corruptions used in the T1 and T3 evaluations."""
    kernel = np.zeros((13, 13), dtype=np.float32)
    kernel[6, :] = 1 / 13
    gaussian_noise = rng.normal(0, 18, clean.shape)
    impulses = rng.random(clean.shape)
    salt_pepper = clean.copy()
    salt_pepper[impulses < 0.025] = 0
    salt_pepper[impulses >= 0.975] = 255
    return (
        ("Gaussian noise (sigma 18)", np.clip(clean + gaussian_noise, 0, 255).astype(np.uint8)),
        ("Salt and pepper noise (5% expected)", salt_pepper),
        ("Horizontal motion blur (13 pixels)", cv.filter2D(clean, -1, kernel)),
    )


def uneven_lighting(clean):
    lighting = np.linspace(0.30, 1.0, clean.shape[1])
    return np.round(clean * lighting).astype(np.uint8)


def noise_and_blur_rows():
    rng = np.random.default_rng(42)
    for name in ("example_1.png", "example_2.jpg"):
        frame = read_image(ROOT / "Examples" / name)
        if frame is None:
            raise ValueError(f"Cannot decode experimental reference: {name}")
        clean = cv.cvtColor(downscale_frame(frame), cv.COLOR_BGR2GRAY)
        for case, corrupted in noise_and_blur_cases(clean, rng):
            base_row = {"image": name, "condition": case,
                        "width": clean.shape[1], "height": clean.shape[0]}
            yield {**base_row, "method": "unfiltered",
                   "psnr_db": round(psnr(clean, corrupted), 4)}
            for method in FILTERS:
                filtered, elapsed = measure_median(filter_image, corrupted, method)
                yield {**base_row, "method": method, "median_ms": round(elapsed, 6),
                       "psnr_db": round(psnr(clean, filtered), 4)}


def lighting_rows():
    # Render the ink mask directly so neither tested threshold defines the truth.
    truth = np.zeros((360, 640), dtype=np.uint8)
    cv.rectangle(truth, (111, 21), (529, 339), 255, 2)
    letters = np.random.default_rng(42).integers(65, 91, size=(8, 12))
    for row, line in enumerate(letters):
        for col, letter in enumerate(line):
            cv.putText(truth, chr(letter), (126 + col * 34, 52 + row * 39),
                       cv.FONT_HERSHEY_SIMPLEX, 0.75, 255, 2)
    ink = truth > 0
    clean = np.where(ink, 28, 240)
    uneven = uneven_lighting(clean)
    filtered = filter_image(uneven, "gaussian")
    for method in THRESHOLDS:
        binary, elapsed = measure_median(threshold_image, filtered, method)
        predicted = binary > 0
        intersection = np.count_nonzero(predicted & ink)
        union = np.count_nonzero(predicted | ink)
        yield {
            "image": "synthetic 8x12 puzzle", "condition": "Lighting gradient (0.30 to 1.00)",
            "width": truth.shape[1], "height": truth.shape[0], "method": method,
            "median_ms": round(elapsed, 6), "foreground_iou": round(intersection / union, 6),
        }


def run_experiments(output):
    results = [*noise_and_blur_rows(), *lighting_rows()]
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ("image", "condition", "width", "height", "method", "median_ms",
              "psnr_db", "foreground_iou", "opencv_version", "numpy_version")
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({**result, "opencv_version": cv.__version__,
                             "numpy_version": np.__version__})
    print(f"Saved {len(results)} experimental results to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", help="Camera index, video path, or image folder (default: 0)")
    mode.add_argument("--experiments", action="store_true", help="Run the headless experiments")
    parser.add_argument("--filter", choices=FILTERS, default="gaussian")
    parser.add_argument("--threshold", choices=THRESHOLDS, default="adaptive")
    parser.add_argument("--snapshots", type=Path, default=ROOT / "snapshots")
    parser.add_argument("--output", type=Path, default=ROOT / "T1_experiment_results.csv",
                        help="Output CSV for --experiments")
    args = parser.parse_args()
    try:
        if args.experiments:
            run_experiments(args.output)
        else:
            value = args.source if args.source is not None else "0"
            source = int(value) if value.isascii() and value.isdecimal() else Path(value)
            run_live(source, args.filter, args.threshold, args.snapshots)
    except (OSError, ValueError, cv.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
