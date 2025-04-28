import os
import json
from datetime import datetime
from typing import List, Dict, Set, Tuple
import concurrent.futures
from loguru import logger

# ----------------------------
# Fast file counter with iterative scanning
# ----------------------------
def count_files_fast(dir_path: str, extensions: Set[str]) -> int:
    """
    Efficiently count files with specified extensions in a directory using iterative scanning.
    
    Args:
        dir_path: Path to the target directory
        extensions: Set of valid file extensions (lowercase with dot, e.g. {".jpg", ".png"})
    
    Returns:
        int: Number of matching files
    """
    if not os.path.isdir(dir_path):
        logger.warning(f"Invalid directory: {dir_path}")
        return 0

    file_count = 0
    dir_stack = [dir_path]  # Use stack for DFS directory traversal
    
    while dir_stack:
        current_dir = dir_stack.pop()
        try:
            with os.scandir(current_dir) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        dir_stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        file_ext = os.path.splitext(entry.name)[1].lower()
                        if file_ext in extensions:
                            file_count += 1
        except Exception as scan_error:
            logger.warning(f"Directory scan failed: {current_dir} - {scan_error}")
    
    return file_count

# ----------------------------
# Gallery configuration
# ----------------------------
GALLERY_AEB = {
    "gallery_name": "dl_aebs",
    "gallery_source": ["AEB(private)", "SSLAD(public)"],
    "gallery_author": "data_closing",
    "gallery_path": [
        # NOTE: RM private dataset, before 20250101 
        "/defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_1",
        "/defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_2",
        "/defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_3",
        "/defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_4",
        "/defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_5",
        "/defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_6",
        "/defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_7",
        "/defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_8",
        "/defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_10",
        "/defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_11",

        # NOTE: RM private dataset, after 20250401,
        "/defaultShare/0nfs_defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_4",
        "/defaultShare/0nfs_defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_5",
        "/defaultShare/0nfs_defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_6",
        "/defaultShare/0nfs_defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_10",
        
        # "/defaultShare/0nfs_defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_7",
        # "/defaultShare/0nfs_defaultShare/data_closing/frames/aebs/aebs_ganglong_shengang_all_126w_frames_5f/batch_8",
        

        # NOTE: RM private dataset, before 20250101
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231128_frames_5f/batch_1",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231128_frames_5f/batch_2",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231128_frames_5f/batch_3",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231128_frames_5f/batch_4",

        "/defaultShare/data_closing/frames/aebs/C40A_videos_231220_frames_2s/batch_1",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231220_frames_2s/batch_2",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231220_frames_2s/batch_3",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231220_frames_2s/batch_4",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231220_frames_2s/batch_5",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231220_frames_2s/batch_6",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231220_frames_2s/batch_7",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231220_frames_2s/batch_8",
        "/defaultShare/data_closing/frames/aebs/C40A_videos_231220_frames_2s/batch_9",

        "/defaultShare/data_closing/frames/aebs/C40A_videos_231226_frames_5f/batch_1",

        # NOTE: public dataset
        "/defaultShare/data_closing/frames/sslad_156w/batch_1",
        "/defaultShare/data_closing/frames/sslad_156w/batch_2",
        "/defaultShare/data_closing/frames/sslad_156w/batch_3",
        "/defaultShare/data_closing/frames/sslad_156w/batch_4",
        "/defaultShare/data_closing/frames/sslad_156w/batch_5",
        "/defaultShare/data_closing/frames/sslad_156w/batch_6",
        "/defaultShare/data_closing/frames/sslad_156w/batch_7",
        "/defaultShare/data_closing/frames/sslad_156w/batch_8",
        "/defaultShare/data_closing/frames/sslad_156w/batch_9",
        "/defaultShare/data_closing/frames/sslad_156w/batch_10",
    ]
}

# ----------------------------
# Parallelized gallery scanner
# ----------------------------
def summarize_gallery(paths: List[str], valid_exts: Tuple[str, ...] = (".jpg", ".JPG")) -> Dict[str, int]:
    """
    Generate summary of image files across multiple directories using parallel processing.
    
    Args:
        paths: List of directory paths to scan
        valid_exts: Valid file extensions to include
    
    Returns:
        Dict: Summary dictionary with path counts and total
    """
    summary = {}
    total_files = 0

    # Preprocess: Deduplicate paths while preserving order
    seen_paths = set()
    unique_paths = [p for p in paths if not (p in seen_paths or seen_paths.add(p))]
    
    # Normalize extensions to lowercase with dot
    ext_set = {ext.lower() for ext in valid_exts}

    # Parallel execution with dynamic thread pool
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() * 2) as executor:
        # Create future->path mapping
        future_to_path = {
            executor.submit(count_files_fast, path, ext_set): path
            for path in unique_paths
        }

        # Process completed scans
        for future in concurrent.futures.as_completed(future_to_path):
            path = future_to_path[future]
            try:
                count = future.result()
            except Exception as e:
                logger.error(f"Scan failed for {path}: {e}")
                count = 0
                
            summary[path] = count
            total_files += count
            logger.info(f"[{count:>7}] files in {path}")

    summary["__total__"] = total_files
    return summary

# ----------------------------
# Main execution flow
# ----------------------------
if __name__ == "__main__":
    logger.info("Initiating optimized gallery scan...")
    
    # Execute parallel scan
    result_data = summarize_gallery(GALLERY_AEB["gallery_path"])
    
    # Generate timestamped output filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"{GALLERY_AEB['gallery_name']}_gallery_summary_{timestamp}.json"
    
    # Save results with indentation
    with open(output_file, "w") as json_file:
        json.dump(result_data, json_file, indent=2)
    
    logger.success(f"Scan completed. Total files: {result_data['__total__']:,}")
    logger.info(f"Output saved to: {output_file}")
    
    # Print Markdown table
    print("\n### AEB Gallery Image Summary\n")
    print("| Path | Image Count |")
    print("|------|-------------|")

    for path in GALLERY_AEB["gallery_path"]:
        count = result_data.get(path, 0)
        print(f"| `{path}` | {count} |")

    print(f"| **Total** | **{result_data['__total__']}** |")