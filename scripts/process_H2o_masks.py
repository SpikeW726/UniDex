import argparse
import cv2
from pathlib import Path
from tqdm import tqdm

from process_Taco import HandMaskGenerator, MODEL_PATHS


def find_h2o_cam4_sequences(data_root: Path):
    all_img_root = data_root / "all_img"
    if not all_img_root.exists():
        raise FileNotFoundError(f"H2O all_img directory not found: {all_img_root}")

    sequences = []
    for subject_dir in sorted(all_img_root.glob("subject*_ego")):
        for session_dir in sorted(subject_dir.glob("*")):
            if not session_dir.is_dir():
                continue
            for seq_dir in sorted(session_dir.glob("*")):
                cam4_dir = seq_dir / "cam4"
                rgb_dir = cam4_dir / "rgb"
                if rgb_dir.exists():
                    sequences.append(cam4_dir)

    return sequences


def sequence_matches_filters(cam4_dir: Path, subjects, sessions, sequences):
    rel_parts = cam4_dir.parts[-4:]
    subject, session, sequence, camera = rel_parts
    if camera != "cam4":
        return False
    if subjects and subject not in subjects:
        return False
    if sessions and session not in sessions:
        return False
    if sequences and sequence not in sequences:
        return False
    return True


def process_h2o_masks(
    data_root: str,
    overwrite: bool = False,
    limit_sequences: int = None,
    limit_frames: int = None,
    subjects=None,
    sessions=None,
    sequences=None,
):
    data_root = Path(data_root)
    cam4_dirs = find_h2o_cam4_sequences(data_root)
    cam4_dirs = [
        cam4_dir
        for cam4_dir in cam4_dirs
        if sequence_matches_filters(cam4_dir, subjects, sessions, sequences)
    ]

    if limit_sequences is not None:
        cam4_dirs = cam4_dirs[:limit_sequences]

    print(f"Found {len(cam4_dirs)} H2O cam4 sequences.")
    mask_generator = HandMaskGenerator(MODEL_PATHS)

    for cam4_dir in tqdm(cam4_dirs, desc="Processing H2O sequences"):
        rgb_dir = cam4_dir / "rgb"
        mask_dir = cam4_dir / "mask"
        mask_dir.mkdir(exist_ok=True)

        frame_paths = sorted(rgb_dir.glob("*.png"))
        if limit_frames is not None:
            frame_paths = frame_paths[:limit_frames]

        if not overwrite:
            existing_masks = list(mask_dir.glob("*.png"))
            if len(existing_masks) >= len(frame_paths) and len(frame_paths) > 0:
                continue

        for frame_path in tqdm(frame_paths, desc=str(cam4_dir.relative_to(data_root)), leave=False):
            mask_path = mask_dir / frame_path.name
            if mask_path.exists() and not overwrite:
                continue

            color_image = cv2.imread(str(frame_path))
            if color_image is None:
                print(f"Warning: failed to read RGB frame: {frame_path}")
                continue

            # 输出约定: 手部为 0, 背景为 255
            mask = mask_generator.generate_mask(color_image)
            cv2.imwrite(str(mask_path), mask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate H2O hand masks under data/H2o/all_img/*/*/*/cam4/mask."
    )
    parser.add_argument("--data_root", type=str, default="data/H2o", help="Path to H2O dataset root")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing mask files")
    parser.add_argument("--limit_sequences", type=int, default=None, help="Only process first N sequences")
    parser.add_argument("--limit_frames", type=int, default=None, help="Only process first N frames per sequence")
    parser.add_argument("--subjects", nargs="*", default=None, help="Optional subject filters, e.g. subject1_ego")
    parser.add_argument("--sessions", nargs="*", default=None, help="Optional session filters, e.g. h1 k1")
    parser.add_argument("--sequences", nargs="*", default=None, help="Optional sequence filters, e.g. 0 1")
    args = parser.parse_args()

    process_h2o_masks(
        data_root=args.data_root,
        overwrite=args.overwrite,
        limit_sequences=args.limit_sequences,
        limit_frames=args.limit_frames,
        subjects=args.subjects,
        sessions=args.sessions,
        sequences=args.sequences,
    )
