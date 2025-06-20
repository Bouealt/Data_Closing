import os
import cv2
import math
import copy
import pickle
import argparse
import json
from tqdm import tqdm
from os import path as osp
from concurrent.futures import ProcessPoolExecutor

from pathlib import Path
import numpy as np

DATASETS_TRAIN = {
    'train': 'train.txt',
    'val': 'val.txt',
}

DATASETS_VAL = {
    'test': 'val.txt',
}


def lane_data_prep(root_path,
                   info_prefix,
                   version='v1.0',
                   num_workers=1):
    """Create info file of nuscene dataset.
    Given the raw data, generate its related info file in pkl format.
    Args:
        root_path (str): Path of the data root.
        info_prefix (str): Prefix of the info file to be generated.
        version (str): Version of the data.
            Default: 'v1.0-trainval'
        num_workers: int
    """
    thickness = 16

    train_data_infos = []
    for key, fpath in DATASETS_TRAIN.items():
        file_path = os.path.join(root_path, fpath)
        train_data_samples = []
        with open(file_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                train_data_samples.append(line.strip().split())
            print('train samples: {}'.format(len(train_data_samples)))
        for i in range(int(math.ceil(len(train_data_samples) / 3200))):
            train_samples = copy.deepcopy(train_data_samples[i * 3200: (i + 1) * 3200])
            train_infos = INfoProcessor(root_path, train_samples, thickness, num_workers)()
            print('train infos: {}'.format(len(train_infos)))
            train_data_infos.extend(train_infos)
    print('Total train infos: {}'.format(len(train_data_infos)))

    val_data_infos = []
    for key, fpath in DATASETS_VAL.items():
        file_path = os.path.join(root_path, fpath)
        val_data_samples = []
        with open(file_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                val_data_samples.append(line.strip().split())
            print('val samples: {}'.format(len(val_data_samples)))
        for i in range(int(math.ceil(len(val_data_samples) / 3200))):
            val_samples = copy.deepcopy(val_data_samples[i * 3200: (i + 1) * 3200])
            val_infos = INfoProcessor(root_path, val_samples, thickness, num_workers)()
            print('val infos: {}'.format(len(val_infos)))
            val_data_infos.extend(val_infos)
    print('Total val infos: {}'.format(len(val_data_infos)))

    metadata = dict(version=version)
    data = dict(infos=train_data_infos, metadata=metadata)
    info_train_path = osp.join(root_path, '{}_infos_train_{}.pkl'.format(info_prefix, version))
    with open(info_train_path, 'wb') as file:
        pickle.dump(data, file)
    
    data = dict(infos=val_data_infos, metadata=metadata)
    info_val_path = osp.join(root_path, '{}_infos_val_{}.pkl'.format(info_prefix, version))
    with open(info_val_path, 'wb') as file:
        pickle.dump(data, file)
    return


class INfoProcessor(object):

    def __init__(self, root, samples, thickness=8, num_workers=1):
        self.root = "/" # root
        self.samples = samples
        self.thickness = thickness
        self.num_workers = num_workers

        self.annotation_type = 'mask' # 'points' # 
        if self.annotation_type == 'points':
            self.lane_states = {
                'LL': 0,
                'L': 1,
                'R': 2,
                'RR': 3,
                'STOP': 4,
                'CENTER': 5,
                'L_LANES': 8,
                'R_LANES': 9
            }
            self.roadedge_states = {
                'L_CURB': 6,
                'R_CURB': 7
            }
        if self.annotation_type == 'mask':
            self.label_color_flag = False # True
            self.line_ids = [6, 2, 3, 1, 4]
    def _process_single(self, worker_id):
        samples = self.samples[worker_id::self.num_workers]
        data_infos = []
        for i, sample in enumerate(tqdm(samples)):
            # try:
            img_info = self.obtain_img_info(sample)
            if img_info is None:
                continue
            if isinstance(img_info, list):
                data_infos.extend(img_info)
            elif isinstance(img_info, dict):
                data_infos.append(img_info)
            # except:
            #     continue
        return data_infos


    def load_mask(self, maskname):
        """
        Read a segmentation mask for training.
        Args:
            idx (int): Data index.
        Returns:
            numpy.ndarray: segmentation mask.
        """
        label_color = cv2.imread(maskname, cv2.IMREAD_UNCHANGED)

        if len(label_color.shape) < 3:
            label_color = np.expand_dims(label_color, 2)

        if self.label_color_flag:
            # Convert to label 0..c
            label = self.convert_label(label_color)
        else:
            label = label_color[:, :, 0:1]

        return label[:, :, 0]

    def mask_cvt_lane_points(self, maskname):
        label_color = cv2.imread(maskname)

        if len(label_color.shape) < 3:
            label_color = np.expand_dims(label_color, 2)

        # Use image height to choose thresold for sampling lane points
        lab_h, lab_w = label_color.shape[0], label_color.shape[1]
        thr = 15  # pixel threshold in 1080x1920
        if lab_h > 150 and lab_h <= 399:
            thr = 4
        if lab_h > 399 and lab_h < 550:
            thr = 8

        if self.label_color_flag:
            # Convert to label 0..c
            label = self.convert_label(label_color)
        else:
            label = label_color[:, :, 0:1]

        shapes = []
        max_row_cnt = 0
        for lane_id in self.line_ids:
            locations = np.where(label == lane_id)
            if len(locations[0]) <= 0:
                continue
            max_y = np.max(locations[0])  # max y
            min_y = np.min(locations[0])  # min y
            if max_y - min_y < (int)(thr * 3):  # and (lane_id == 6 or lane_id == 2 or lane_id == 3):
                continue

            cnt = 0
            lane = []
            for y in range(min_y + 1, max_y, thr):
                rows = np.where(label[y, :, :] == lane_id)
                if len(rows[0]) <= 0:
                    continue
                middle_index = rows[0].shape[0] // 2
                x = rows[0][middle_index]

                cnt += 1
                lane.append((x, y))

            if len(lane) > 3:
                coords = []
                for i in range(len(lane) - 1, -1, -1):
                    # coords.append(lane[i][0])
                    # coords.append(lane[i][1])
                    if lane[i][0] >= 0 and lane[i][1] >= 0:
                        coords.append((lane[i][0] * 1.0, lane[i][1] * 1.0))
                shapes.append(coords)

        id_classes = [1 for i in range(len(shapes))]
        id_instances = [i + 1 for i in range(len(shapes))]
        # return shapes, id_classes, id_instances
        return shapes

    def convert_label(self, label_color):
        # Convert label with color to label class: 0..c
        # 0: void, 1 - LL, 2 - L, 3 - R, 4 - RR, 5 - STOP, 6 - CENTER,
        label = np.zeros((label_color.shape[0], label_color.shape[1], 1), dtype=np.uint8)
        label[label_color[:, :, 0:1] == 10] = 1
        label[label_color[:, :, 0:1] == 20] = 2
        label[label_color[:, :, 0:1] == 30] = 3
        label[label_color[:, :, 0:1] == 40] = 4
        # label[label_color[:, :, 0:1] == 50] = 5  # STOP - without type and color property
        # Add some lane labels here...
        label[label_color[:, :, 0:1] == 60] = 6  # CENTER
        return label

    def load_points(self, jsonname):
        shapes = []
        if not os.path.exists(jsonname):
            print("Json file not exist: " + jsonname)
            return shapes
        ############# Load json file ##################
        with open(jsonname, 'r', encoding='utf-8') as f:
            try:
                cfg = json.load(f)
            except:
                print("Read json error: " + jsonname)
                return shapes
            lanes = cfg['shapes']
            for lane in lanes:
                state = lane['label']  # LL, L, R, RR, STOP, CENTER, L_CURB, R_CURB, L_LANES, R_LANES
                # if state in self.lane_states or state in self.roadedge_states:
                if state in self.roadedge_states:
                    points = lane['points']
                    if len(points) < 2:
                        continue
                    coords = []
                    for pt in points:
                        if pt[0] >= 0 and pt[1] >= 0:
                            coords.append((pt[0] * 1.0, pt[1] * 1.0)) # (x, y)
                    shapes.append(coords)
        return shapes

    # @timeout_decorator.timeout(10, timeout_exception=StopIteration)
    def obtain_img_info(self, sample):
        img_line = sample[0]
        img_line = img_line[1 if img_line[0] == '/' else 0::]
        img_path = os.path.join(self.root, img_line)
        img_name = img_line.replace('/', ',')

        img = cv2.imread(img_path)

        anno_line = sample[1]
        anno_line = anno_line[1 if anno_line[0] == '/' else 0::]
        anno_path = os.path.join(self.root, anno_line)
        if self.annotation_type == 'mask':
            lanes = self.mask_cvt_lane_points(anno_path)
        else:
            lanes = self.load_points(anno_path)
        if len(lanes) == 0:
            return None
        lanes = [list(set(lane)) for lane in lanes]  # remove duplicated points
        lanes = [lane for lane in lanes if len(lane) >= 2]  # remove lanes with less than 2 points
        lanes = [sorted(lane, key=lambda x: x[1]) for lane in lanes]  # sort by y

        # img_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        # for idx, points in enumerate(lanes):
        #     for p_curr, p_next in zip(points[:-1], points[1:]):
        #         pt1 = (int(round(p_curr[0])), int(round(p_curr[1])))
        #         pt2 = (int(round(p_next[0])), int(round(p_next[1])))
        #         img_mask = cv2.line(img_mask, pt1, pt2, color=(idx + 1,), thickness=self.thickness)
        #
        # img_mask_path = osp.join(self.root, 'img_mask')
        # os.makedirs(img_mask_path, exist_ok=True)
        img_mask_path = osp.join('img_mask', img_name.replace('.jpg', '.npz'))
        # np.savez_compressed(osp.join(self.root, img_mask_path), img_mask)

        img_info = {
            'img_name':    img_name,
            'img_path':    img_path,
            'img_mask':    img_mask_path,
            'img_shape':   img.shape,
            'lane_points': lanes,
        }
        # # Only for test
        # import shutil
        # path = '/data/sets/img_mask/'
        # shutil.rmtree(path, ignore_errors=True)
        # os.makedirs(path, exist_ok=True)
        # img[img_mask > 0] = np.array([0, 0, 255], dtype=np.uint8)
        # image = Image.fromarray(img[:, :, ::-1], mode="RGB")
        # image.save(osp.join(path, '{}.jpg'.format(img_name)))
        # import sys
        # sys.exit()
        return img_info

    def __call__(self):
        if self.num_workers > 1:
            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                data_infos = list(executor.map(self._process_single, range(self.num_workers)))
            data_infos_all = []
            for data_infos_ in data_infos:
                data_infos_all.extend(data_infos_)
        else:
            data_infos_all = self._process_single(0)
        return data_infos_all


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Data preprocessing for stlane dataset.')
    parser.add_argument('--root', type=str, default='/data/sets/stlane')
    parser.add_argument('--version', type=str, default='v1.0')
    parser.add_argument('--num-workers', type=int, default=32)

    args = parser.parse_args()

    lane_data_prep(
        root_path=args.root,
        info_prefix='stlane',
        version=args.version,
        num_workers=args.num_workers
    )
