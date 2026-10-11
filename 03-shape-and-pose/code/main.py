"""
main.py - runs Parts A, B, C and D of the 2D shape & pose assignment
====================================================================

    python main.py --data <folder with the 5 images and snatch_F_blur.mp4> --show

    --show        display every result while it is produced (use this for the
                  screen recording). Esc turns the display off.
    --parts A B   run only some parts (B re-uses the masks saved by A)
    --out DIR     where results go (default: ../outputs next to this folder)

Expected input files (Course Material):
    frame_00019.jpg  frame_00022.jpg  frame_00025.jpg  frame_00034.jpg
    frame_00075.jpg  snatch_F_blur.mp4

Models are downloaded automatically on the first run:
    yolo11m-seg.pt, yolo11m-pose.pt (Ultralytics) and, with MediaPipe >= 0.10.30,
    pose_landmarker_full.task (Google).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)



def main():
    root = os.path.dirname(HERE)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(root, "data"),
                    help="folder with the 5 images and the video")
    ap.add_argument("--out", default=os.path.join(root, "outputs"))
    ap.add_argument("--models", default=os.path.join(root, "models"))
    ap.add_argument("--parts", nargs="*", default=["A", "B", "C", "D"],
                    choices=["A", "B", "C", "D"])
    ap.add_argument("--show", action="store_true", help="display results (screen recording)")
    ap.add_argument("--still_ms", type=int, default=2500, help="display time per figure")
    ap.add_argument("--fps", type=float, default=8.0, help="playback rate of the Part D video")
    args = ap.parse_args()

    # Check the libraries are installed in THIS Python (VS Code / Code Runner
    # may use a different Python than the one `pip` installs into).
    need_mods = ["cv2", "numpy", "matplotlib"]
    if set(args.parts) & {"A", "C", "D"}:
        need_mods.append("ultralytics")
    if "C" in args.parts:
        need_mods.append("mediapipe")
    import importlib.util
    lacking = [m for m in need_mods if importlib.util.find_spec(m) is None]
    if lacking:
        pkg = {"cv2": "opencv-python"}
        sys.exit(f"Missing Python packages: {lacking}\nInstall them into the Python that runs "
                 f"this script with:\n  \"{sys.executable}\" -m pip install "
                 + " ".join(pkg.get(m, m) for m in lacking))

    from common import FRAMES, VIDEO      # (imports cv2, so only after the check)

    need = (FRAMES if set(args.parts) & {"A", "C"} else []) + ([VIDEO] if "D" in args.parts else [])
    missing = [f for f in need if not os.path.exists(os.path.join(args.data, f))]
    if missing:
        sys.exit(f"Missing in '{os.path.abspath(args.data)}': {missing}\n"
                 f"Pass --data <folder with the course files>.")
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    masks = None
    if "A" in args.parts:
        import part_a_shape_histogram as part_a
        masks = part_a.run(args)
    if "B" in args.parts:
        import part_b_hu_moments as part_b
        part_b.run(args, masks)
    if "C" in args.parts:
        import part_c_pose as part_c
        part_c.run(args)
    if "D" in args.parts:
        import part_d_activity as part_d
        part_d.run(args)

    if args.show:
        import cv2
        cv2.destroyAllWindows()
    print(f"\nDone in {time.time() - t0:.0f} s. Results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
