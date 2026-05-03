"""
可视化重定向结果：
  - 灵巧手渲染图（h5 中的 rgb_images）
  - 场景原图（原始 all_img/rgb，不做任何修改）
  - 融合图（场景 mask 掉人手 + 贴上灵巧手渲染，复用 base_retarget 的 _merge_rgbd_images 逻辑）

用法：
    python scripts/visualize_retarget.py \
        --h5  data/H2o/retarget_RGBD/subject1_ego/o1/7/cam4/Inspire.h5 \
        --data_root data/H2o \
        --frames 0 5 10 \
        --output output/visualize_retarget
"""

import argparse
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

# 确保仓库根目录在 sys.path 中，以复用 src/ 下的工具函数
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------- 复用 base_retarget 的合并逻辑 ----------
def _merge_rgbd(hand_rgb: np.ndarray, hand_depth: np.ndarray,
                scene_rgb: np.ndarray, scene_depth: np.ndarray):
    """场景为底，深度比较后叠入灵巧手，与 base_retarget._merge_rgbd_images 完全一致"""
    merged_rgb = scene_rgb.copy()
    merged_depth = scene_depth.copy()
    hand_valid = (hand_depth > 0) & ((scene_depth == 0) | (hand_depth < scene_depth))
    merged_rgb[hand_valid] = hand_rgb[hand_valid]
    merged_depth[hand_valid] = hand_depth[hand_valid]
    return merged_rgb, merged_depth


# ---------- 加载原始场景 RGBD（复用 H2o._load_scene_rgbd 逻辑）----------
def _load_scene_rgbd(data_root: Path, relative_path: str, frame_idx: int,
                     mask_hand: bool = True):
    """
    读取 H2o 原始 RGB / depth / mask，与 src/dataset/H2o._load_scene_rgbd 一致。
    mask_hand=True 时把 mask==0（手部）的 depth 置零，模拟 "人手被去掉" 后的场景。
    """
    base = data_root / 'all_img' / relative_path
    frame_str = f"{frame_idx:06d}.png"

    rgb_path = base / 'rgb' / frame_str
    depth_path = base / 'depth' / frame_str
    mask_path = base / 'mask' / frame_str

    if not rgb_path.exists():
        raise FileNotFoundError(f"RGB 文件不存在: {rgb_path}")
    if not depth_path.exists():
        raise FileNotFoundError(f"Depth 文件不存在: {depth_path}")

    rgb = cv2.imread(str(rgb_path))
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0

    mask = None
    if mask_path.exists():
        mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = (mask_raw > 0).astype(np.uint8)  # 0=手, 1=背景

    if mask_hand and mask is not None:
        rgb = rgb * mask[:, :, None]
        depth = depth * mask

    return rgb, depth, mask


# ---------- 把 3 张图拼成一行 ----------
def _side_by_side(imgs, labels=None, label_color=(255, 255, 0)):
    """把多张 HxW 或 HxWx3 图横向拼接，可选在左上角加文字标签"""
    processed = []
    for img in imgs:
        if img.ndim == 2:  # 深度图：归一化到 0-255 灰度
            valid = img[img > 0]
            if len(valid) > 0:
                vmin, vmax = valid.min(), valid.max()
                disp = np.clip((img - vmin) / (vmax - vmin + 1e-6) * 255, 0, 255).astype(np.uint8)
            else:
                disp = np.zeros_like(img, dtype=np.uint8)
            disp_bgr = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)
        else:
            disp_bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
        processed.append(disp_bgr)

    # 统一高度（取最小高度做 resize）
    min_h = min(p.shape[0] for p in processed)
    resized = []
    for p in processed:
        if p.shape[0] != min_h:
            scale = min_h / p.shape[0]
            p = cv2.resize(p, (int(p.shape[1] * scale), min_h))
        resized.append(p)

    concat = np.concatenate(resized, axis=1)

    if labels:
        for i, label in enumerate(labels):
            x_offset = sum(r.shape[1] for r in resized[:i])
            cv2.putText(concat, label, (x_offset + 8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2, cv2.LINE_AA)

    return concat


# ---------- 主流程 ----------
def visualize(h5_path: Path, data_root: Path, frame_indices: list, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, 'r') as f:
        # 元数据
        relative_path = f['metadata'].attrs.get('sequence_index', None)
        if relative_path is None:
            # 兼容老版本：从 h5 路径推断 relative_path
            parts = h5_path.parts
            # 格式: .../retarget_RGBD/subject/session/seq/cam4/Inspire.h5
            idx = parts.index('retarget_RGBD') if 'retarget_RGBD' in parts else None
            if idx is not None:
                relative_path = str(Path(*parts[idx + 1:-1]))
            else:
                raise ValueError(f"无法从 h5 路径推断 relative_path: {h5_path}")

        total_frames = int(f['metadata'].attrs['total_frames'])
        print(f"序列路径: {relative_path}，共 {total_frames} 帧")

        # 如果没有指定帧号，均匀采样 5 帧
        if not frame_indices:
            frame_indices = np.linspace(0, total_frames - 1, 5, dtype=int).tolist()

        for frame_idx in frame_indices:
            if frame_idx >= total_frames:
                print(f"跳过帧 {frame_idx}（超出范围 {total_frames}）")
                continue

            # 1. 灵巧手渲染图
            hand_rgb = f['frames']['rgb_images'][frame_idx].copy()       # uint8, RGB
            hand_depth = f['frames']['depth_images'][frame_idx].copy()   # float16
            hand_depth = hand_depth.astype(np.float32)

            # 2. 原始场景图（不做 mask）
            try:
                scene_rgb_raw, scene_depth_raw, _ = _load_scene_rgbd(
                    data_root, relative_path, frame_idx, mask_hand=False)
            except FileNotFoundError as e:
                print(f"  [警告] 帧 {frame_idx}: {e}，跳过场景加载")
                scene_rgb_raw = np.zeros_like(hand_rgb)
                scene_depth_raw = np.zeros_like(hand_depth)

            # 3. 融合图（场景 mask 人手 + 贴灵巧手）
            try:
                scene_rgb_masked, scene_depth_masked, mask = _load_scene_rgbd(
                    data_root, relative_path, frame_idx, mask_hand=True)
            except FileNotFoundError:
                scene_rgb_masked = scene_rgb_raw
                scene_depth_masked = scene_depth_raw

            merged_rgb, _ = _merge_rgbd(hand_rgb, hand_depth, scene_rgb_masked, scene_depth_masked)

            # 4. 拼图并保存
            labels = ['hand_render', 'scene_original', 'merged']
            panel = _side_by_side([hand_rgb, scene_rgb_raw, merged_rgb], labels=labels)
            out_path = output_dir / f"frame_{frame_idx:06d}.jpg"
            cv2.imwrite(str(out_path), panel)
            print(f"  已保存: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="可视化灵巧手重定向 RGB 效果")
    parser.add_argument('--h5', type=str, required=True,
                        help='单个 h5 文件路径，如 data/H2o/retarget_RGBD/subject1_ego/o1/7/cam4/Inspire.h5')
    parser.add_argument('--data_root', type=str, default='data/H2o',
                        help='H2o 数据集根目录（默认 data/H2o）')
    parser.add_argument('--frames', nargs='*', type=int, default=None,
                        help='指定帧号列表，如 0 5 10；不填则均匀采 5 帧')
    parser.add_argument('--output', type=str, default='output/visualize_retarget',
                        help='输出目录（默认 output/visualize_retarget）')
    args = parser.parse_args()

    visualize(
        h5_path=Path(args.h5),
        data_root=Path(args.data_root),
        frame_indices=args.frames or [],
        output_dir=Path(args.output),
    )


if __name__ == '__main__':
    main()
