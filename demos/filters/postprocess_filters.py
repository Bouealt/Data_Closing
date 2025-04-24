"""
# yueba02351_100200161879_30165_20250417200342_4_8229184d0e84e14065ad7282e400f29f.filters.json
{
  "pedestrian_crossing_filter": {
    "have_pedestrian_crossing": false
  }
}
"""
import os
import shutil
from loguru import logger
from typing import Optional, Tuple

from data_closing.utils.common_io_utils import get_file_list, load_json_cached


def stat_and_copy_crossing_videos(
    filter_output_path: str,
    source_video_dir: Optional[str] = None,
    target_video_dir: Optional[str] = None,
    valid_video_exts: Tuple[str, ...] = (".mp4",),
):
    """
    Statistically analyze pedestrian crossing videos and optionally copy them.

    Args:
        filter_output_path (str): Path containing JSON filter results.
        source_video_dir (Optional[str]): Path where raw videos are located.
        target_video_dir (Optional[str]): Path to copy valid videos to.
        valid_video_exts (Tuple): Valid video file extensions.
    """
    # Load .json files
    all_paths, _ = get_file_list(filter_output_path, [".json"])
    json_paths = [p for p in all_paths if p.endswith(".filters.json")]
    json_names = [os.path.basename(p) for p in json_paths]
    logger.info(f"Loaded {len(json_paths)} filter JSON files ending with '.filters.json'.")

    count = 0
    crossing_video_basenames = []

    for path, name in zip(json_paths, json_names):
        result = load_json_cached(path)
        cross_info = result.get("pedestrian_crossing_filter", {})
        if cross_info.get("have_pedestrian_crossing", False):
            count += 1
            basename = name.replace(".filters.json", "")  # <-- remove double extension
            crossing_video_basenames.append(basename)

    logger.success(f"Total videos with pedestrian crossing: {count}")

    # Copy videos if needed
    if target_video_dir and source_video_dir:
        os.makedirs(target_video_dir, exist_ok=True)
        copied = 0

        for base in crossing_video_basenames:
            found = False
            for ext in valid_video_exts:
                video_path = os.path.join(source_video_dir, base + ext)
                if os.path.exists(video_path):
                    shutil.copy2(video_path, os.path.join(target_video_dir, os.path.basename(video_path)))
                    copied += 1
                    found = True
                    break
            if not found:
                logger.warning(f"Video not found for {base} with supported extensions.")

        logger.success(f"Copied {copied} videos to {target_video_dir}.")


# Example usage
if __name__ == "__main__":
    filter_output_path = "/qsjiang/dataclosing/tmp/data_closing/demo_output"
    source_video_dir = "/qsjiang/dataclosing/tmp/data_closing/demo_output"
    target_video_dir = "/qsjiang/dataclosing/tmp/data_closing/selected_pedestrian_crossing"

    stat_and_copy_crossing_videos(
        filter_output_path,
        source_video_dir=source_video_dir,
        target_video_dir=target_video_dir
    )
