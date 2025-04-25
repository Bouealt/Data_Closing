import os
import cv2
import argparse
from tqdm import tqdm
import numpy as np

from engine.utils import getlist, safe_mkdir, group_batch, safe_rmdir, safe_mkdir_rm
from engine.chromadb import EngineChromaDB
from loguru import logger


def parse_args():
    parser = argparse.ArgumentParser(description='two-step deplicator and retreval.')
    parser.add_argument('task_id', type=int, help='task style id')
    parser.add_argument('path_output', type=str, help='fastdup output path.')
    parser.add_argument('path_database', type=str, help='two-step deduplicator output path.')
    
    parser.add_argument('-ig',  '--gallery_images_path', type=str, help='Images gallery, add new ChromaDB(task_id=0) or gallery images(task_id=1).')
    parser.add_argument('-iq',  '--query_images_path', type=str, help='The path to the query, which can be either an absolute path to an image or a folder.')
    parser.add_argument('-is',  '--query_images_path_results', type=str, default="tmp/work_query", help='The path to query results.')
    
    parser.add_argument('-stf', '--fastdup_similarity_threshold', type=float, default=0.9, help='For the similarity threshold in FastDu, default 0.9.')
    parser.add_argument('-stc', '--chromadb_similarity_threshold', type=float, default=0.9, help='For the ChromaDB similarity threshold, default 0.9')
    parser.add_argument('-sfr', '--retrieval_similarity_threshold', type=float, default=0.5, help='Retrieval image similar in DataBase, default 0.5.')
    parser.add_argument('-men', '--model_embedding_name', type=str, default="dinov2b", help='Whether use dinov2 to get feature vectors.')
    parser.add_argument('-met', '--collection_type', default='rm', help='dataset type for embedding.')
    
    parser.add_argument('-fo',  '--is_overwrite', action="store_true", help='Optional flag to overwrite existing fastdup results.')
    parser.add_argument('-mp',   '--method_process_raw_data', type=str, default=None, help='the method of handling raw data, like copy, remove, record.')
    
    parser.add_argument('-np',  '--num', type=int, default=-1, help='Save n image in processing method')
    parser.add_argument('-nt',  '--topk', type=int, default=10, help='The number of nearest neighbors to search for image')
    
    # ROI param setting
    parser.add_argument('-cg', '--crop_gallery_images_coord', nargs='+', type=int, default=[], help='Crop coordinates in the format: x1 y1 x2 y2')
    parser.add_argument('-cq', '--crop_query_images_coord', nargs='+', type=int, default=[], help='Crop coordinates in the format: x1 y1 x2 y2')
    parser.add_argument('-ct', '--crop_temp_path', type=str, default="tmp/crop_results", help='root folder to save crop temp results')
    parser.add_argument('-rt',  '--is_remove_temp_path', action="store_true", help='Optional flag to overwrite existing fastdup results.')
    
    args = parser.parse_args()
    return args


def check_task(task_id, gallery_images_path, query_images_path):
    """
    Check the task requirements and validate the provided paths.
    Tasks1
        # Insertion task, just two-step duplicator.
    Task2:
        # Retrieval trak, ChromaDB(two-step duplicator or new inserttask) + retrieval.
        #   1.If gallery_images_path is empty, retrieve from the original ChromaDB
        #   2.If gallery_images_path is not empty, retrieve from the corresponding images in gallery_images_path.
    Parameters:
        task_id (int): The ID of the task. Should be either 0 or 1.
        gallery_images_path (str): The path to the gallery images.
        query_images_path (str): The path to the query images.

    Returns:
        tuple: A tuple containing a boolean indicating whether the task is valid,
               and an integer representing the task type.
               -1 for invalid task;
               1 for retrieval data from chromadb from provided gallery images;
               0 for retrieval data from chromadb from history gallery images.
               
    """
    # Insertion task, just two-step duplicator.
    if task_id == 0:
        if not gallery_images_path:
            logger.info("Gallery images path must be provided for task_id 0")
            return False, -1
        else:
            return True, 1

    # Retrieval trak, ChromaDB(two-step duplicator or new inserttask) + retrieval.
    elif task_id == 1:
        # NOTE: Retrieve task querypath must exist
        if not query_images_path:
            logger.info("Query images path must be provided for task_id 1")
            return False, -1

        # If gallery_images_path is empty, retrieve from the original ChromaDB
        if not gallery_images_path:
            logger.info("Gallery images path is not provided for task_id 1")
            return True, 0
        else:
            logger.info("Gallery images path is provided for task_id 1")
            return True, 1
    else:
        logger.info(f"Current supported task id [0, 1], please modify task_id {task_id}.")
        return False, -1


def converter_images_to_crop(images_source, crop_temp_path, roi_coord):
    logger.info(f"=> Process crop image save to tmp folder: {crop_temp_path}.")
    safe_mkdir(crop_temp_path)
    x1, y1, x2, y2 = [int(num) for num in roi_coord]
    assert x1 < x2
    assert y1 < y2
    
    map_images_to_crop = {}
    target_images_list, target_images_names = getlist(images_source, ['.jpg', '.png'])
    logger.info(f"=> Load toal {len(target_images_list)} images from {images_source}.")
    for img_path, img_name in tqdm(zip(target_images_list, target_images_names)):
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), 1)
        img_h, img_w, _ = img.shape
        img_x1 = max(0, x1)
        img_y1 = max(0, y1)
        img_x2 = min(img_w - 1, x2)
        img_y2 = min(img_h - 1, y2)
        # crop
        crop_image = img[img_y1:img_y2, img_x1:img_x2, :]
        crop_image_path = os.path.join(crop_temp_path, img_name)
        cv2.imencode('.jpg', crop_image)[1].tofile(crop_image_path)
    
        map_images_to_crop[crop_image_path] = img_path
    logger.info('=> Crop temp image save done.')
    
    return map_images_to_crop


def Runner(path_database, args):
    return EngineChromaDB(
        path_database,
        fastdup_similarity_threshold=args.fastdup_similarity_threshold,
        chromadb_similarity_threshold=args.chromadb_similarity_threshold,
        retrieval_similarity_threshold=args.retrieval_similarity_threshold,
        is_overwrite=args.is_overwrite,
        model_embedding_name=args.model_embedding_name,
        collection_type = args.collection_type
    )

    
if __name__ == '__main__':
    args = parse_args()
    logger.info("=> Parameter information:")
    for arg in vars(args):
        logger.info(f"{arg}: {getattr(args, arg)}")
    
    # status_build_gallery, 1=orignial_ChromaDB, 0=gallery_ChromaDB
    status_task_id, status_build_gallery = check_task(args.task_id, args.gallery_images_path, args.query_images_path)
    logger.info(f"=> Task_id: {args.task_id}, task task is verified: {status_task_id}, gallery build is verified: {status_build_gallery}.")
    assert status_task_id
    assert args.method_process_raw_data in ['', 'copy', 'remove'], "method_process_raw_data just support '', 'copy', 'remove'."
    path_database = args.path_database
    logger.info(f"=> ChrombaDB features from provided gallery images, from {path_database}.")
    safe_mkdir(path_database)
    
    # Step1: Crop ROI gallery image, then save to tmp folder
    map_gallery_images_to_crop = {}
    map_query_images_to_crop = {}
    
    # TODO: 自定义模块
    # Crop raw images just insert stage.
    if status_build_gallery == 1:
        if args.crop_gallery_images_coord:
            crop_temp_path = os.path.join(args.crop_temp_path, "crop_gallery_images")
            map_gallery_images_to_crop = converter_images_to_crop(args.gallery_images_path, crop_temp_path, args.crop_gallery_images_coord)
        else:
            target_images_list, target_images_names = getlist(args.gallery_images_path, ['.jpg', '.png'])
            map_gallery_images_to_crop = dict(zip(target_images_list, target_images_list))


    # Step2: Crop ROI query image, then save to tmp folder. 
    # NOTE: Crop query images just retrieval stage.
    if args.task_id == 1: 
        if args.crop_query_images_coord:
            crop_temp_path = os.path.join(args.crop_temp_path, "crop_query_images")
            map_query_images_to_crop = converter_images_to_crop(args.query_images_path, crop_temp_path, args.crop_query_images_coord)
        else:
            target_images_list, target_images_names = getlist(args.query_images_path, ['.jpg', '.png'])
            map_query_images_to_crop = dict(zip(target_images_list, target_images_list))
        
    # If it is an insertion task, process the gallery image.
    #   1.FastDup extact features & first eduplicate.
    #   2.ChomraDB eduplicate & insertion ChomaDB.
    enginer = Runner(path_database, args)
    
    
    # Method(Data Deduplication): fastdup+chromaDB, the path to ChromaDB needs to be specified for different tasks.
    if args.task_id == 0:
        # Two-Step dedup, put build gallery images feature in ChromaDB.
        grouped_images = group_batch(args.crop_temp_path) if args.crop_gallery_images_coord and args.crop_temp_path else group_batch(args.gallery_images_path)
        group_idx = 1
        counts_insertion = 0
        group_counts = len(grouped_images)
        
        for group_idx, imgs_list in enumerate(grouped_images, 1):
            grouped_map_gallery_images_to_crop = {k: map_gallery_images_to_crop[k] for k in set(imgs_list) & map_gallery_images_to_crop.keys()}
            logger.info(f"=> process {group_idx}/{group_counts} group images, with {len(imgs_list)} samples.")
            
            # fastdup output dir
            path_output = os.path.join(args.path_output, f"batch_{group_idx}")
            logger.info(f"=> start process {group_idx}/{group_counts}, log path {path_output}.")
            safe_mkdir_rm(path_output)
            
            # first dedupicator init.
            enginer.create_model_embedding(grouped_map_gallery_images_to_crop, path_output)
            
            # second deduplicator, insertion ChomaDB.
            group_counts_insertion = enginer.insert_remove_duplicate_images(copy_and_database=args.method_process_raw_data)
            counts_insertion += group_counts_insertion
        
        logger.info(f"=> update {counts_insertion} samples from {args.gallery_images_path}.")
        if counts_insertion > 0:
            enginer.chromadb_duplicate_logs([args.gallery_images_path, counts_insertion])
        
        images_list_path = os.path.join(path_output, "images_list.txt")
        logger.info(f"=> ChromaDB collections information after update, {enginer.client.list_collections()} collections.")
        logger.info(f"=> Total {enginer.collection.count()} samples after the two deduplication, and save images list to the {images_list_path}.")
        np.savetxt(images_list_path, enginer.collection.get()['ids'], fmt='%s')
        
    
    # Method(Data retrieval): Use FastDup to extract features from the target images, and search the material library, \
        # which includes historically provided data or data generated from a provided gallery path.
    if args.task_id == 1:
        # If you create a new gallery, extract and deduplicate the features of the gallery first
        if status_build_gallery == 1:
            # Two-Step dedup, put build gallery images feature in ChromaDB.
            grouped_images = group_batch(args.crop_temp_path) if args.crop_gallery_images_coord and args.crop_temp_path else group_batch(args.gallery_images_path)
            group_idx = 1
            counts_insertion = 0
            group_counts = len(grouped_images)
            
            for group_idx, imgs_list in enumerate(grouped_images, 1):
                grouped_map_gallery_images_to_crop = {k: map_gallery_images_to_crop[k] for k in set(imgs_list) & map_gallery_images_to_crop.keys()}
                logger.info(f"=> process {group_idx}/{group_counts} group images, with {len(imgs_list)} samples.")
                
                path_output = os.path.join(args.path_output, f"batch_{group_idx}")
                logger.info(f"=> start process {group_idx}/{group_counts}, log path {path_output}.")
                safe_mkdir_rm(path_output)
                
                # first dedupicator init.
                enginer.create_model_embedding(grouped_map_gallery_images_to_crop, path_output)
                
                # second deduplicator, insertion ChomaDB.
                group_counts_insertion = enginer.insert_remove_duplicate_images(copy_and_database=args.method_process_raw_data)

                counts_insertion += group_counts_insertion
                
            logger.info(f"=> update {counts_insertion} samples from {args.gallery_images_path}.")
            if counts_insertion > 0:
                enginer.chromadb_duplicate_logs([args.gallery_images_path, counts_insertion])

        enginer.retrieval_from_chromaDB(map_query_images_to_crop, args.query_images_path_results, args.topk)
    
    
    # NOTE: remove tmp folder
    if args.is_remove_temp_path:
        safe_rmdir(args.crop_temp_path)