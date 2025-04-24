import os
import argparse
import json
import yaml
from typing import List

from engine.utils import group_batch, safe_mkdir_rm
from engine.chromadb import EngineChromaDB
from loguru import logger


def parse_args():
    parser = argparse.ArgumentParser(description="EngineChromaDB image insertion pipeline.")
    parser.add_argument("--path_database_root", default="/defaultShare/data_closing/database", help="Root path for the database.")
    parser.add_argument("--task_id", default="aebs", help="Task ID for database and output directories.")
    parser.add_argument("--fastdup_similarity_threshold", type=float, default=0.9)
    parser.add_argument("--chromadb_similarity_threshold", type=float, default=0.9)
    parser.add_argument("--retrieval_similarity_threshold", type=float, default=0.5)
    parser.add_argument("--is_overwrite", type=bool, default=True)
    parser.add_argument("--model_embedding_name", default="dinov2b")
    parser.add_argument("--collection_type", default="rm")
    parser.add_argument("--path_frame_root", default="/defaultShare/data_closing/frames")
    parser.add_argument("--two_step_deduplicated", default=True, help="Enable two-step deduplication.")
    parser.add_argument("--deduplicated_image_keep", type=int, default=1)
    parser.add_argument("--gallery_folder_path", default="", help="Gallery dataset path (if not using config).")
    parser.add_argument("--path_output_root", default="/defaultShare/data_closing/output/log")
    parser.add_argument("--config_path", default=None, help="Optional path to config file (.jsonl or .yaml)")
    return parser.parse_args()


def load_gallery_config(config_path: str) -> List[dict]:
    """
    Loads gallery configuration from a JSONL or YAML file.

    Args:
        config_path (str): Path to the configuration file.

    Returns:
        List[dict]: List of gallery configuration dictionaries.
    """
    if config_path.endswith(".jsonl"):
        with open(config_path, "r", encoding="utf-8") as f:
            return [json.loads(line.strip()) for line in f if line.strip()]
    elif config_path.endswith((".yaml", ".yml")):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    else:
        raise ValueError("Unsupported config file type. Use .jsonl or .yaml")


def gallery_images_insert_chromadb(args, gallery_paths: List[str]):
    """
    Processes gallery image batches and inserts them into ChromaDB with optional deduplication.

    Args:
        args (argparse.Namespace): Parsed arguments containing configuration for insertion.
        gallery_paths (List[str]): List of gallery folder paths to be processed.

    Returns:
        None
    """
    path_database = os.path.join(args.path_database_root, args.task_id.lower())
    os.makedirs(path_database, exist_ok=True)
    logger.info(f"=> [ChromaDB] Database path: {path_database}")
    logger.info(f"=> [Output] Log/embedding output root: {args.path_output_root}")
    logger.info(f"=> [Config] Parameters: {args}")

    engine_chromadb = EngineChromaDB(
        path_database,
        fastdup_similarity_threshold=args.fastdup_similarity_threshold,
        chromadb_similarity_threshold=args.chromadb_similarity_threshold,
        retrieval_similarity_threshold=args.retrieval_similarity_threshold,
        is_overwrite=args.is_overwrite,
        model_embedding_name=args.model_embedding_name,
        collection_type=args.collection_type
    )

    for gallery_path in gallery_paths:
        grouped_images = group_batch(gallery_path)
        total_groups = len(grouped_images)
        total_inserted = 0

        project_name = gallery_path.replace(os.path.join(args.path_frame_root, f"{args.task_id.lower()}/"), "")
        logger.info(f"=> [Gallery] Project name: {project_name} ({len(grouped_images)} groups)")

        for idx, img_list in enumerate(grouped_images, 1):
            output_path = os.path.join(args.path_output_root, args.task_id.lower(), f"batch_{idx}")
            safe_mkdir_rm(output_path)

            logger.info(f"=> [Group {idx}/{total_groups}] Processing {len(img_list)} images to {output_path}")
            img_map = {img: img for img in img_list}

            engine_chromadb.create_model_embedding(img_map, output_path)
            inserted = engine_chromadb.chromadb_insert_deduplicated_image(
                output_path,
                two_step_deduplicated=args.two_step_deduplicated,
                deduplicated_image_keep=args.deduplicated_image_keep
            )
            total_inserted += inserted

        logger.info(f"=> [Gallery] Inserted {total_inserted} samples from {gallery_path}")
        if total_inserted > 0:
            engine_chromadb.chromadb_duplicate_logs([gallery_path, total_inserted])


if __name__ == "__main__":
    args = parse_args()
    logger.info("=> [Start] Parameter summary:")
    for key in vars(args):
        logger.info(f"{key}: {getattr(args, key)}")

    if args.config_path:
        gallery_configs = load_gallery_config(args.config_path)
        for config in gallery_configs:
            args.task_id = config.get("gallery_name", args.task_id)
            paths = config.get("gallery_path", [])
            if paths:
                logger.info(f"=> [Config] Start processing gallery '{args.task_id}' with {len(paths)} path(s)")
                gallery_images_insert_chromadb(args, paths)
    else:
        paths = args.gallery_folder_path
        if not paths or (isinstance(paths, str) and len(paths) < 10):
            logger.warning(f"=> [Error] Invalid gallery_folder_path: {paths}")
        else:
            if isinstance(paths, str):
                paths = [paths]
            gallery_images_insert_chromadb(args, paths)
