"""Assemble an overview video from the sim host's JPEG frames (or salvage an unfinished Motion-JPEG AVI).

Run with Isaac Sim's python.sh (its OpenCV writes Motion-JPEG AVI; it has no FFmpeg):
    python.sh sim/assemble_video.py --frames <run>/video_frames --out <run>/demo.avi [--fps 15]
    python.sh sim/assemble_video.py --salvage <broken.avi> --out <fixed.avi> [--fps 15]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def jpegs_in(blob):
    """Every complete JPEG (SOI ... EOI) inside a byte string, in order."""
    start = 0
    while True:
        soi = blob.find(b"\xff\xd8\xff", start)
        if soi < 0:
            return
        eoi = blob.find(b"\xff\xd9", soi + 3)
        if eoi < 0:
            return
        yield blob[soi:eoi + 2]
        start = eoi + 2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--frames", type=Path, help="folder of NNNNNN.jpg frames")
    source.add_argument("--salvage", type=Path, help="unfinished Motion-JPEG AVI")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=15.0)
    args = parser.parse_args()
    if args.frames:
        images = (cv2.imread(str(p)) for p in sorted(args.frames.glob("*.jpg")))
    else:
        images = (cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in jpegs_in(args.salvage.read_bytes()))
    video, count = None, 0
    for image in images:
        if image is None:
            continue
        if video is None:
            h, w = image.shape[:2]
            video = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"MJPG"), args.fps, (w, h))
        video.write(image)
        count += 1
    if video is None:
        raise SystemExit("no frames found")
    video.release()
    print(f"video: {args.out} ({count} frames, {count / args.fps:.0f} s)")


if __name__ == "__main__":
    main()
