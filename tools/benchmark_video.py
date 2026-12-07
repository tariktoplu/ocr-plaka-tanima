from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))
import cv2

from app.config_loader import load_config
from app.pipeline.stream_processor import StreamProcessor


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure video decode separately from shared detector/tracker processing")
    parser.add_argument("--video", required=True)
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    config = load_config(args.config)
    cv2.setNumThreads(max(1, int(config.get("performance", {}).get("runtime_threads", 2))))
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {args.video}")
    processor = StreamProcessor(config)
    frames = 0
    decode_seconds = process_seconds = 0.0
    peak_rss = None
    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None
    while not args.max_frames or frames < args.max_frames:
        start = time.perf_counter()
        ok, frame = cap.read()
        decode_seconds += time.perf_counter() - start
        if not ok or frame is None:
            break
        start = time.perf_counter()
        processor.process(frame, frames, frames / max(cap.get(cv2.CAP_PROP_FPS) or 25, 1))
        process_seconds += time.perf_counter() - start
        frames += 1
        if process:
            rss = process.memory_info().rss
            peak_rss = max(peak_rss or 0, rss)
    cap.release()
    total = decode_seconds + process_seconds
    report = {"frames": frames, "decode_seconds": decode_seconds, "processing_seconds": process_seconds, "total_seconds": total, "end_to_end_fps": frames / total if total else None, "decode_only_fps": frames / decode_seconds if decode_seconds else None, "peak_rss_mb": peak_rss / 1048576 if peak_rss else None, "detection_interval": config.get("performance", {}).get("detection_interval")}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
