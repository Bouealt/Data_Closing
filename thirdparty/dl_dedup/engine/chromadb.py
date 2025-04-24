import os
import shutil
from tqdm import tqdm
import concurrent.futures

import fastdup
import chromadb
from chromadb.config import Settings

import numpy as np
import pandas as pd
import time
from loguru import logger

# user defined modules
from .utils import get_clusters, safe_mkdir, safe_mkdir_rm, get_values_by_keys


class EngineChromaDB():
    def __init__(self, db_path, 
                 fastdup_similarity_threshold = 0.9,
                 chromadb_similarity_threshold = 0.9,
                 retrieval_similarity_threshold = 0.5,
                 deduplicated_image_keep = 2,
                 collection_name = 'Feats',
                 collection_type = 'rm',
                 metadata = {"hnsw:space": "cosine"}, 
                 is_overwrite = True,
                 model_embedding_name = 'dinov2b',
                 model_embedding_dim = {
                     'dinov2b': 768,
                     'fastdup': 576,
                     'dinov2s': 384,
                     'clip': 512,
                     'clip336': 768,
                     'clip14': 768,
                     'resnet50': 1000,
                     'efficientnet': 1000,
                 }
                 ):
        
        assert 0 <= fastdup_similarity_threshold <= 1, \
            "Fastdup_similarity_threshold must be between 0 and 1"
        assert 0 <= chromadb_similarity_threshold <= 1, \
            "Chromadb_similarity_threshold must be between 0 and 1"
        assert 0 <= retrieval_similarity_threshold <= 1, \
            "Retrieval_similarity_threshold must be between 0 and 1"
            
        assert model_embedding_name in model_embedding_dim.keys(), \
            "The specified model embedding name is invalid"
        assert model_embedding_dim[model_embedding_name] > 0, \
            "The specified model embedding dimension must be greater than zero"
        
        # fastdup, First deduplicator, may by use others mebdding encoder.
        self.is_overwrite = is_overwrite
        self.model_embedding_name = model_embedding_name
        # models link, https://github.com/visual-layer/fastdup/blob/main/fastdup/definitions.py#L79
        self.model_embedding_dim = model_embedding_dim
        self.collection_name = f"{collection_name}_{model_embedding_name}_{model_embedding_dim[model_embedding_name]}_{collection_type}"
        self.collection_type = collection_type
        
        # gallery configs.
        self.gallery_images = None
        self.gallery_images_map = None # for ROI
        self.work_dir = None
        self.work_query = None
        self.work_vis = None
        
        # similarity configs, allowed values 0->1
        self.fastdup_similarity_threshold = fastdup_similarity_threshold
        self.chromadb_similarity_threshold = chromadb_similarity_threshold
        self.retrieval_similarity_threshold = retrieval_similarity_threshold
        
        # NOTE: 表示保留图片是第一阶段还是第二阶段去重的图片, 2表示删除两阶段去重后的重复图片,1表示删除一阶段去重后的重复图片
        self.deduplicated_image_keep = deduplicated_image_keep
        assert self.deduplicated_image_keep in [1, 2]
        assert self.collection_type in ['rm', 'public', 'private', 'other']
        
        # ChormaDB, Second deduplicator
        self.chromadb_path = db_path        
        self.client = chromadb.PersistentClient(path=self.chromadb_path)
        logger.info(f"=> ChromaDB, connect to database successful, have {self.client.list_collections()} collections.")
        self.collection = self.client.get_or_create_collection(name=self.collection_name, metadata=metadata)
        logger.info(f'=> ChormaDB, amount of data already: {self.collection.count()} from {self.collection_name} collection from {db_path}.')

    # Step1: extract embedding model create.
    def create_model_embedding(self, gallery_images_map, work_dir_root):
        """_summary_
        ccthreshold:Threshold for running connected components to find clusters of similar images. Allowed values 0->1
        Args:
            input_images (_type_): _description_
            work_dir_root (_type_): _description_
            cc_threshold (float, optional): _description_. Defaults to 0.8.
        """
        # NOTE: 创建fastdup的日志文件和可视化文件，着两个文件用来存在日志和可视化的结果展示。
        work_dir = os.path.join(work_dir_root, "work_dir")
        work_vis = os.path.join(work_dir_root, "work_vis")
        os.makedirs(work_dir, exist_ok=True)
        os.makedirs(work_vis, exist_ok=True)
        self.work_dir = work_dir
        self.work_vis = work_vis
        
        # create fastdup
        self.gallery_images = list(gallery_images_map.keys())
        self.gallery_images_map = gallery_images_map
        logger.info(f'(First step), extract embedding model: {self.model_embedding_name}, is_overwrite {self.is_overwrite}.')
        
        self.fd = fastdup.create(input_dir=list(gallery_images_map.keys()), work_dir=work_dir)
        self.fd.run(
            # TODO: model_path=self.model_embedding_name.
            model_path      = '/defaultShare/data_closing/models/dinov2/dinov2_vitb14.onnx', 
            # model_path      = self.model_embedding_name,
            cc_threshold    = self.fastdup_similarity_threshold, 
            overwrite       = self.is_overwrite, 
            d               =   self.model_embedding_dim[self.model_embedding_name])
        # Get a summary of the run showing potentially problematic files
        logger.info('Fastdup(First step) run finished.')
        logger.info(f'Fastdup(First step), {self.fd.summary()}.')

    
    # Step2: extract features, first setp duplicate
    # NOTE: If it is for adding new entries, set copy_and_database to 'remove'. If it is for retrieval, set copy_and_database to 'copy' or None.
    def insert_remove_duplicate_images(self, copy_and_database=''):
        # First duplicate, default from fastdup.
        connected_components_df, _ = self.fd.connected_components()
        clusters_df = get_clusters(connected_components_df)
        if clusters_df is None:
            logger.info("No connected components found. Adjusting parameters or adding more data may help.")
            cluster_images_to_keep = self.gallery_images
            list_of_duplicates = []
        else:
            cluster_images_to_keep = []
            list_of_duplicates = []
            for cluster_file_list in clusters_df.filename:
                # keep first file, discard rest
                keep = cluster_file_list[0]
                discard = cluster_file_list[1:]
                cluster_images_to_keep.append(keep)
                list_of_duplicates.extend(discard)
                
        logger.info(f"Fastdup(First step), found {len(set(list_of_duplicates))} highly similar images to discard.")
        logger.info('ChromaDB(Second step), duplicate images start to insert into database.')
        # NOTE: # list_of_duplicates means the duplicate images that use first deduplicator.-> list(set(self.gallery_images) - set(first_duplicated_image_set))
        # duplicated_image_list means the duplicate images that use second deduplicator. ->list(set(self.gallery_images) - set(two_step_duplicated_image_set))
        deduplicated_image_counts, duplicated_image_list = self.chromadb_duplicate_image(list_of_duplicates)
        logger.info('ChromaDB(Second step), duplicate images insert database finished.')
        
        # update two-step duplicated images
        if self.deduplicated_image_keep == 2:
            list_of_duplicates = duplicated_image_list
        
        list_of_duplicates = get_values_by_keys(self.gallery_images_map, list_of_duplicates)
        if copy_and_database == 'copy':
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
                list(tqdm(executor.map(self.copy_duplicate_image, list_of_duplicates), total=len(list_of_duplicates)))
        elif copy_and_database == 'remove':
            list_of_duplicates = get_values_by_keys(self.gallery_images_map, list_of_duplicates)
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
                list(tqdm(executor.map(self.remove_images, list_of_duplicates), total=len(list_of_duplicates)))
        else:
            logger.info("ChromaDB(Second step), Do not do any processing for the image, if necessary, set method_process_raw_data is copy or move.")
                
        return deduplicated_image_counts


    # Step3: second step duplicate
    def chromadb_duplicate_image(self, duplicated_image_set):
        # deduplicated images after first duplicator.
        deduplicated_image_set = list(set(self.gallery_images) - set(duplicated_image_set))
        
        # load images features    
        filenames, feature_vec = fastdup.load_binary_feature(
            os.path.join(self.work_dir, "atrain_features.dat"), 
            d=self.model_embedding_dim[self.model_embedding_name]
        )   
        duplicate_images_vector = [feature_vec[filenames.index(img_path)] for img_path in deduplicated_image_set]
        
        start_time = time.time()
        # NOTE: Search for similar images in the ChromaDB database based on vectors and delete them.
        deduplicated_image_set_keep = []
        # ChromaDB had samples.
        if self.collection.count() > 0:
            # query top1 similar image
            results = [self.collection.query(query_embeddings=vector.tolist(), n_results=1) for vector in duplicate_images_vector]
            
            database_save_list = [(None, None)] * len(duplicate_images_vector)
            # NOTE: vectorized similarity threshold judgment. results is dict, default include distance(not similarity).
            # ChombaDB query API, https://www.datacamp.com/tutorial/chromadb-tutorial-step-by-step-guide
            similar_scores = [result['distances'][0][0] if result['ids'][0] else np.inf for result in results]
            
            # BUG(done), similarity
            # valid_indices = np.where(np.array(similar_scores) < self.chromadb_similarity_threshold)[0].tolist()
            valid_indices = np.where((1.0 - np.array(similar_scores)) < self.chromadb_similarity_threshold)[0].tolist()
            
            for idx in valid_indices:
                img_vector = duplicate_images_vector[idx]
                img_path = deduplicated_image_set[idx]
                database_save_list[idx] = (img_vector.tolist(), img_path)
                deduplicated_image_set_keep.append(img_path)
                
            # remove None item
            database_save_list = [item for item in database_save_list if item[0] is not None]
            
        # ChromaDB had no samples.
        else:
            database_save_list = []
            for i, vector in enumerate(duplicate_images_vector):
                database_save_list.append((vector.tolist(), deduplicated_image_set[i]))
            # All samples were added to the database
            deduplicated_image_set_keep = deduplicated_image_set
        
        assert len(database_save_list) == len(deduplicated_image_set_keep), \
            "The length of the database save list does not match the length of the deduplicated image collection"
        
        logger.info(f'{len(duplicate_images_vector)} cost time is %.5f'%(time.time()-start_time))
        for v,i in database_save_list:
            self.collection.add(embeddings=[v], ids=[i])
        
        # deduplicated images counts, duplicated images list after two-step duplicator.
        return len(database_save_list), list(set(self.gallery_images) - set(deduplicated_image_set_keep))


    # Step3: just insert deduplicated images after first step duplicate.
    def chromadb_insert_deduplicated_image(self, work_dir, two_step_deduplicated = True, deduplicated_image_keep = 2):
        # NOTE: 表示保留图片是第一阶段还是第二阶段去重的图片, 2表示删除两阶段去重后的重复图片,1表示删除一阶段去重后的重复图片
        deduplicated_image_keep = int(deduplicated_image_keep)
        assert deduplicated_image_keep in [1, 2], "deduplicated_image_keep must be either 1 or 2"
        work_dir = os.path.join(work_dir, "work_dir") if "work_dir" not in work_dir else work_dir

        # Load deduplicated images
        filenames, feature_vecs = fastdup.load_binary_feature(
            os.path.join(work_dir, "atrain_features.dat"), 
            d=self.model_embedding_dim[self.model_embedding_name]
        )
        logger.info(f"ChromaDB(Second step), load deduplicated {len(feature_vecs)} images from {work_dir}.")

        start_time = time.time()
        feature_vecs_list = [vec.tolist() for vec in feature_vecs]
        deduplicated_image_set_keep = []
        feature_vecs_new, ids_new = [], []

        if two_step_deduplicated and self.collection.count() > 0:
            logger.info("=>Perform parallel query to identify unique features.")
            # Perform parallel query to identify unique features
            with concurrent.futures.ThreadPoolExecutor() as executor:
                futures = {executor.submit(self.collection.query, query_embeddings=vec, n_results=1): i for i, vec in enumerate(feature_vecs_list)}
                for future in concurrent.futures.as_completed(futures):
                    idx = futures[future]
                    result = future.result()
                    score = result['distances'][0][0] if result['ids'][0] else np.inf
                    if (1.0 - score) < self.chromadb_similarity_threshold:
                        feature_vecs_new.append(feature_vecs_list[idx])
                        ids_new.append(filenames[idx])
                        deduplicated_image_set_keep.append(filenames[idx])
        else:
            feature_vecs_new, ids_new = feature_vecs_list, filenames

        # Method 1: insert new and unique images to ChromaDB in 1 batch.
        # Insert new and unique images to ChromaDB, BUG more than ChromaDB max BatchSize.
        # if feature_vecs_new:
        #     self.collection.add(embeddings=feature_vecs_new, ids=ids_new)
        #     logger.info(f'ChromaDB(Second step), insert {len(feature_vecs_new)} images into {self.collection_name} collection, cost time is {time.time() - start_time:.5f} seconds')
        #     logger.info(f"ChromaDB(Second step), {self.collection.count()} images in.")

        # Method 2:Insert new and unique images to ChromaDB in batches
        # batch_size = 32768  # Max batch size(ChromaDB max bs: 41666), 32768=2^15
        batch_size = 4096  # Max batch size(ChromaDB max bs: 41666), 32768=2^15
        logger.info(f"=> ChromaDB(Second step), performing batch insert of {len(feature_vecs_new)} images into {self.collection_name} collection, batch size {batch_size}.")
        total_inserted = 0

        for i in range(0, len(feature_vecs_new), batch_size):
            batch_features = feature_vecs_new[i:i + batch_size]
            batch_ids = ids_new[i:i + batch_size]
            self.collection.add(embeddings=batch_features, ids=batch_ids)
            total_inserted += len(batch_features)

        logger.info(f'ChromaDB(Second step), inserted {total_inserted} images into {self.collection_name} collection, total cost time is {time.time() - start_time:.5f} seconds')
        logger.info(f"ChromaDB(Second step), {self.collection.count()} images in.")

        # 删除两步去重后的重复图片
        if deduplicated_image_keep != 2:
            list_of_duplicates = list(set(filenames) - set(deduplicated_image_set_keep))
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
                executor.map(self.remove_images, list_of_duplicates)

        return len(feature_vecs_new)

    # step4: update chromadb counts.
    def chromadb_duplicate_logs(self, save_csv_info):
        # TODO: modify path info.
        # save_csv_info = [[self.gallery_images, len(database_save_list)]]
        logger.info(f"ChromaDB count log, update info, {save_csv_info}")
        if not isinstance(save_csv_info[0], list):
            save_csv_info = [save_csv_info]
        
        database_info_path = os.path.join(self.chromadb_path, 'database_info.csv')
        csv_save_df = pd.DataFrame(save_csv_info, columns=['Dataset', 'Count'])
        if not os.path.exists(database_info_path):
            csv_save_df.to_csv(database_info_path, index=False)
            logger.info(f"ChromaDB count log, {database_info_path} is created and saved")
        else:
            existing_df = pd.read_csv(database_info_path)
            existing_df = pd.concat([existing_df, csv_save_df], ignore_index=True)
            existing_df.to_csv(database_info_path, index=False)
            logger.info(f"ChromaDB count log, {database_info_path} is append saved, count :{save_csv_info}")
   

    def remove_duplicate_images(self):
        connected_components_df, _ = self.fd.connected_components()
        clusters_df = get_clusters(connected_components_df)
        cluster_images_to_keep = []
        list_of_duplicates = []

        for cluster_file_list in clusters_df.filename:
            # keep first file, discard rest
            keep = cluster_file_list[0]
            discard = cluster_file_list[1:]

            cluster_images_to_keep.append(keep)
            list_of_duplicates.extend(discard)

        logger.info(f"Found {len(set(list_of_duplicates))} highly similar images to discard")
        list_of_duplicates = get_values_by_keys(self.gallery_images_map, list_of_duplicates)
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            list(tqdm(executor.map(self.remove_images, list_of_duplicates), total=len(list_of_duplicates)))


    def retrieval_from_chromaDB(self, query_images_map, work_query, query_fastdup_similarity_threshold=1.0, n_results=10):
        # query images work_dir
        work_dir = os.path.join(work_query, "work_dir")
        safe_mkdir_rm(work_dir)
        query_images = list(query_images_map.keys())
        
        # query images extract features
        fastdup.create(
            input_dir=query_images, 
            work_dir=work_dir
        ).run(
            # model_path=self.model_embedding_name, 
            model_path='/defaultShare/data_closing/models/dinov2/dinov2_vitb14.onnx', 
            cc_threshold=query_fastdup_similarity_threshold, 
            overwrite=self.is_overwrite, 
            d=self.model_embedding_dim[self.model_embedding_name])
        
        # generate query features from fastdup work_dir
        filenames, feature_vecs = fastdup.load_binary_feature(
            os.path.join(work_dir, "atrain_features.dat"), 
            d=self.model_embedding_dim[self.model_embedding_name]
        )
        
        # The retrieval results for each image are stored in a separate folder, query_work/image_name
        total_all = []
        for feature_vec in feature_vecs:
            # NOTE: Normalized feature vector.
            # norms = np.linalg.norm(img_vector, axis=0, keepdims=True)
            # img_vector = img_vector / norms
            # results = self.collection.query(query_embeddings=img_vector.tolist())
            
            # tips: query similar images from ChromaDB dataset.
            results = self.collection.query(query_embeddings=feature_vec.tolist(), n_results=n_results)
            similar_ids = results['ids'][0]
            similar_scores = results['distances'][0]
            # similar_ids = [id for id, score in list(zip(similar_ids, similar_scores)) if score > self.retrieval_similarity_threshold]
            similar_ids = [id for id, score in list(zip(similar_ids, similar_scores)) if (1.0-score) > self.retrieval_similarity_threshold]
            total_all.extend(similar_ids)
         
        logger.info(f"=> total query {len(total_all)} samples from {self.chromadb_path}.")

        # update for copy raw samples
        self.work_query = os.path.join(work_query, "query_results")
        os.makedirs(self.work_query, exist_ok=True)
        logger.info(f"=> total {len(total_all)} samples from {self.chromadb_path}, after map!")
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            list(tqdm(executor.map(self.retrieval_images_from_chromadb, total_all), total=len(total_all)))


    # copy samples 
    def retrieval_images_from_fastdup(self, img_path):
        name = os.path.basename(img_path)
        # shutil.copy(img_path, os.path.join(self.result, 'results', 'retrieval_images', name))
        assert False, "not impl"

  
    def retrieval_images_from_chromadb(self, img_path):
        # logger.info(os.path.join(self.work_query, os.path.basename(img_path)))
        if os.path.exists(img_path):
            shutil.copy(img_path, os.path.join(self.work_query, os.path.basename(img_path)))

        
    def copy_duplicate_image(self, img_path):
        shutil.copy(img_path, os.path.join(self.work_vis, os.path.basename(img_path)))

        
    def remove_images(self, img_path):
        os.remove(img_path)