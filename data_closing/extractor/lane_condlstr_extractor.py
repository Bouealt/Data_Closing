import os
import sys
import cv2
import glob
import numpy as np
import torch
import torch.nn as nn
import os.path as osp
import torch.cuda.amp as amp
import torch.distributed as dist
import torch.backends.cuda as cuda
import torch.backends.cudnn as cudnn
from torch.cuda.amp import autocast
from contextlib import suppress
from tqdm import tqdm
from typing import Dict, List, Optional, Any
from torchvision.transforms import Compose

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


# sys.path.append('/liuzhuo/reps/CondLSTR')

from .lane_condlstr_model.modeling import inferences
from .lane_condlstr_model.modeling import models
from .lane_condlstr_model.modeling.inferences.utils import obtain_colors
from .lane_condlstr_model.utils import Bar, to_device
from .lane_condlstr_model.lanenet_c40a import LANENET_C40A_OS8_NEW128_BLOCK2244_WITHROADEDGE_DECODER
from .lane_condlstr_model.transform_vanish_point_image import Compose as ComposeSeg, Resize as ResizeSeg, ToTensor as ToTensorSeg
from .lane_condlstr_model.data.datasets.utils import LoadImageFromFile
from .lane_condlstr_model.data.transforms.transforms import *
from .lane_condlstr_model.ransac.lanefitting import fit_lane_points


from ..utils.classes_utils import ClassesParser
from ..core import utils
from ..registry import EXTRACTOR
from .abc_extractor import ABCExtractor

from loguru import logger




def load_checkpoint(fpath):
    if osp.isfile(fpath):
        checkpoint = torch.load(fpath, map_location='cpu')
        print("=> Loaded checkpoint '{}'".format(fpath))
        return checkpoint
    else:
        raise ValueError("=> No checkpoint found at '{}'".format(fpath))



@EXTRACTOR.register_module()
class DetCondlstrExtractor(ABCExtractor):
    """
    Lane detection feature extractor.

    Args:
        config_path (str): Path to model configuration
        vp_model_path (str): Path to vanish point model
        cut_height (int): Cut height for the image
        task (str): Task type
        visualize (bool): Whether to visualize results
        device (str): Computation device (CPU/GPU)
        distributed (bool): Whether to use distributed training
        gpu_ids (str): GPU IDs for computation
        net_card (str): Network card for distributed training
        seed (int): Random seed

    Returns:
        Dict: Lane detection results
    """

    def __init__(
            self,
            config_path: str = '/liuzhuo/reps/CondLSTR/work_dirs/stlane_4gpu_18wjson_att_color_res101_1024x640/model_best.pth.tar',
            vp_model_path: str = '/liuzhuo/reps/CondLSTR/tools/wgma/modelzoos/lane/lane_curb_net_6project/exp0219-2_9.pth',
            logs_dir: str = '/liuzhuo/reps/CondLSTR/output',
            test_dir: str = '/liuzhuo/reps/CondLSTR/output',
            cut_height: int = 128,
            task: str = "lane_det_2d",
            visualize: bool = False,
            device: str = "cuda:0",
            distributed: bool = False,
            gpu_ids: str = "0",
            net_card: str = None,
            seed: int = 42,
            **kwargs
    ) -> None:
        # Save configuration parameters
        self._config_path = config_path
        self._vp_model_path = vp_model_path
        self._cut_height = cut_height
        self._task = task
        self._visualize = visualize
        self._device = device
        self._distributed = distributed
        self._gpu_ids = gpu_ids
        self._net_card = net_card
        self._seed = seed
        self._test_dir = test_dir
        self._logs_dir = logs_dir

        # Set environment variables
        os.environ["CUDA_VISIBLE_DEVICES"] = self._gpu_ids
        if self._net_card:
            os.environ['GLOO_SOCKET_IFNAME'] = self._net_card
            os.environ['NCCL_SOCKET_IFNAME'] = self._net_card

        # Set random seed
        if self._seed is not None:
            self._set_random_seed(self._seed)

        # Configure CUDA settings
        cuda.matmul.allow_tf32 = True
        cudnn.enabled = True
        cudnn.benchmark = True
        cudnn.deterministic = False

        # Initialize distributed training if needed
        self._world_size = 1
        if self._distributed:
            self._init_distributed()

        # Create main lane detection model
        self._model = self._create_model()

        # Create vanish point model
        self._vanish_point_model = self._create_vanish_point_model()

        # Initialize data transform
        self._init_transforms()

        # Initialize inference settings
        self._autocast = suppress
        self._colors = self._obtain_colors(N=20, shuffle=False)
        self._getDataer = GetTransImageDict(cut_height=cut_height)
        self._inference = inferences.create(self._task, visualize=self._visualize, root=self._test_dir)

        logger.info(f"[Extractor/lane_det] Lane detection model initialized successfully")

    def _set_random_seed(self, seed):
        """Set random seed for reproducibility"""
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def _init_distributed(self):
        """Initialize distributed training"""
        torch.cuda.set_device(0)
        dist.init_process_group(backend='nccl', init_method='env://', world_size=self._world_size)
        dist.barrier()

    def _create_model(self):
        """Create and load the lane detection model"""
        norm_layer = nn.SyncBatchNorm if self._distributed else nn.BatchNorm2d
        model = models.create(
            "CondLSTR2DRes101",  # Replace with actual architecture
            norm_layer=norm_layer,
            num_classes=self._get_num_classes(),
            model_path=self._config_path
        ).eval()


        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info('number of params:', n_parameters)

        # Load from checkpoint
        model_path = os.path.join(self._logs_dir, 'model_best.pth.tar')
        if os.path.exists(model_path):
            logger.info("Loading model from {} ...".format(model_path))
            checkpoint = load_checkpoint(model_path)
            ret = model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            print("Model path {} does not exist!".format(model_path))


        # Set model to GPU
        model.eval()
        model.cuda()
        return model

    def _create_vanish_point_model(self):
        """Create and load the vanish point model"""
        # Replace with your actual vanish point model
        vanish_point_model = LANENET_C40A_OS8_NEW128_BLOCK2244_WITHROADEDGE_DECODER([512, 256])
        save_dict = torch.load(self._vp_model_path, map_location='cpu')
        vanish_point_model.load_state_dict(save_dict['net'])
        vanish_point_model.cuda()
        vanish_point_model.eval()
        logger.info(f"[Extractor/lane_det] Successfully loaded vanish point model from: {self._vp_model_path}")
        return vanish_point_model

    def _init_transforms(self):
        """Initialize data transformations"""
        self._transform_img = ResizeSeg((512, 256))
        self._vanish_point_transform_to_net = ComposeSeg(ToTensorSeg())

    def _obtain_colors(self, N=20, shuffle=False):
        """Get color palette for visualization"""
        colors = obtain_colors(N, shuffle=False)
        return colors


    def _get_num_classes(self):
        """Get number of classes for the model"""
        return 21

    def apply(self, data: Dict) -> Dict:
        """
        Process video frames to detect lanes

        Args:
            data (Dict): Input data containing video file and frame information

        Returns:
            Dict: Lane detection results
        """

        metainfo = data["metainfo"]
        video_file = metainfo["video_file"]
        parsed_headers = data.get("parsed_headers", {})
        expected_indices = self.extract_frame_indices(data)
        expected_indices = sorted(expected_indices)

        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            logger.error(f"[Extractor/lane_det] Failed to open video file: {video_file}")
            return {"lane_det": []}

        cap_total_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if expected_indices and expected_indices[-1] >= cap_total_frame_count:
            logger.error(
                f"[Extractor/lane_det] Max frame index from raw json file is greater than mp4 file, maybe something wrong occurs")
            return {"lane_det": []}

        idx = 0
        results = []
        with utils.nesting_tqdm(desc=f"[{self.__class__.__name__}] processing",
                                total=cap_total_frame_count) as pbar:
            while cap.grab():
                if len(expected_indices) == 0:
                    break
                if expected_indices[0] == idx:
                    if (ret := cap.retrieve()) and ret[0]:
                        frame = ret[1]
                        frame_result = self._infer(frame)
                        for item in frame_result:
                            if 'coeff' in item:
                                if isinstance(item['coeff'], np.ndarray):
                                    item['coeff'] = item['coeff'].tolist()
                        results.append({
                            "lane_annotations": frame_result,
                            "frame_id": idx
                        })
                    expected_indices.pop(0)
                pbar.update(1)
                idx += 1

        return {
            utils.camel_to_snake(self.__class__.__name__): results
        }

    def _infer(self, img: np.ndarray):
        """
        Perform lane detection on a single image

        Args:
            img (np.ndarray): Input image in cv2 format [H, W, C]

        Returns:
            List: Lane detection results
        """
        img_h, img_w = img.shape[0], img.shape[1]
        # Save temporary image for processing
        tmp_img_path = os.path.join("/liuzhuo/reps/CondLSTR/tools/wgma/temporal", f"lane_det_tmp_{os.getpid()}.jpg")
        cv2.imwrite(tmp_img_path, img)

        try:
            # Process image with main model
            src_img, preds, attris, overlap_status = self._inference_one_image(
                self._model,
                self._inference,
                self._getDataer,
                self._autocast,
                tmp_img_path,
                delete_flag=False
            )

            # Generate lanes from predictions
            lanes = self._gen_lanes(preds)

            # Process with vanish point model if needed
            # use_seg_model = False
            # if use_seg_model:
            #     lane_segmap, type, color, vpy, roadedge_segmap = self._get_img_type_color_vpy(
            #         self._vanish_point_model,
            #         img,
            #         self._transform_img,
            #         self._vanish_point_transform_to_net,
            #         device=self._device
            #     )
            #     lanes = self._add_lane_type_color(
            #         lanes,
            #         lane_segmap,
            #         type,
            #         color,
            #         roadedge_segmap,
            #         overlap_status,
            #         roadedge_ids=[]
            #     )
            # else:
            lanes = self._add_lane_attris(lanes, attris)

            # Process with ROI if needed
            if len(preds) > 0:
                roi = self._get_roi_boxes(preds, roi_width=680, roi_height=420)
                if len(roi) > 0:
                    # Process ROI region
                    roi_img = src_img[roi[0]:roi[0] + roi[2], roi[1]:roi[1] + roi[3]]
                    roi_img_path = os.path.join("/liuzhuo/reps/CondLSTR/tools/wgma/temporal", f"lane_det_roi_tmp_{os.getpid()}.jpg")
                    cv2.imwrite(roi_img_path, roi_img)

                    roi_img, roi_preds, _, _ = self._inference_one_image(
                        self._model,
                        self._inference,
                        self._getDataer,
                        self._autocast,
                        roi_img_path,
                        delete_flag=False
                    )

                    # Merge lane predictions
                    multi_roi_lanes = []
                    multi_roi_lanes.append(
                        (lanes, (0, 0, src_img.shape[0], src_img.shape[1]), None)
                    )
                    roi_lanes = self._gen_lanes(roi_preds)
                    multi_roi_lanes.append(
                        (roi_lanes, (roi[0], roi[1], roi[2], roi[3]), None)
                    )
                    pred_hw = [src_img.shape[0], src_img.shape[1]]
                    merge_hw = [src_img.shape[0], src_img.shape[1]]
                    lanes = self._merge_roi_prediction(multi_roi_lanes, pred_hw, merge_hw)

            # Post-process lane points
            lane_annotations = fit_lane_points(
                lanes,
                src_img,
                f"frame_{os.getpid()}",
                scale_hw=(1.0, 1.0),
                top_left_point=(0, 0),
                label_hw=(img_h, img_w),
                img_input_hw=(img_h, img_w),
                stretch_px=0
            )

            return lane_annotations

        finally:
            # Clean up temporary files

            if os.path.exists(tmp_img_path):
                os.remove(tmp_img_path)

    def _inference_one_image(self, model, inference, getDataer, autocast, img_path, delete_flag=True):
        """
        Inference for one image
        """
        data_dict = getDataer(img_path)
        data_dict = to_device(data_dict, device='cuda', non_blocking=True)

        with torch.no_grad(), autocast():
            pred_dict = model(data_dict)

            pred_list = inference(pred_dict, data_dict)
        src_img = cv2.imread(img_path)
        img_h = src_img.shape[0]
        img_w = src_img.shape[1]

        preds = []
        attris = []
        for i in range(len(pred_list)):
            points_list, scores_list, attris_list = pred_list[i]['points'], pred_list[i]['scores'], pred_list[i][
                'attris']
            for j, (points, score, attri) in enumerate(zip(points_list, scores_list, attris_list)):
                lane = []
                for pt in points:

                    if pt[0] < 0 or pt[1] < 0 or pt[0] >= img_w or pt[1] >= img_h:
                        continue
                    lane.append(pt)
                preds.append(np.array(lane))
                attris.append(attris_list[j])

        # cv2.imwrite('img.jpg', src_img)
        if delete_flag:
            preds, overlap_status = delete_overlap_points(preds, (img_h, img_w))
        else:
            overlap_status = [0 for _ in range(len(preds))]
        return src_img, preds, attris, overlap_status


    def _gen_lanes(self, predictions):
        """
        Generate lanes from predictions.
        Args:
            predictions (list): predictions.
        Returns:
            list: lane list.
        """
        lanes = []
        for pred in predictions:
            pred = pred.astype(np.int32)
            pts = []
            lane = {}
            for p in pred:
                pts.append([p[1], p[0]])  # (y, x)
            lane['points'] = np.array(pts, np.int32)
            lane['type'] = 1
            lane['color'] = 1
            lanes.append(lane)
        return lanes

    def _add_lane_attris(self, lanes, attris):
        """
        Add lane attributes to the lane list.
        Args:
            lanes (list): lane list.
            attris (list): lane attributes.
        """
        lanetypenum = 9
        for l in range(len(lanes)):
            att = attris[l]
            lanes[l]['type'] = att
            lanes[l]['color'] = 1
            if att > lanetypenum:
                lanes[l]['color'] = 2
                lanes[l]['type'] = att - lanetypenum
            lanes[l]['singledouble'] = 1
            if lanes[l]['type'] in [3, 4, 5, 6, 7]:
                lanes[l]['singledouble'] = 2

        return lanes

    def _get_roi_boxes(self, preds, width=1920, height=1080, roi_width=520, roi_height=320):
        # 获取每个预测框的最小值点
        top_points = []
        for pred in preds:
            if pred.size <= 0:
                continue
            if len(pred) <= 0:
                continue
            min_y_index = np.argmin(pred[:, 1])
            top_points.append(pred[min_y_index])

        if len(top_points) <= 0:
            return []

        # 计算top_points的均值
        mid_points = np.mean(np.array(top_points), axis=0)

        # roi裁剪宽高ratio
        w_ratio = 0.5
        h_ratio = 0.4

        # 根据中心点调整roi的width和height
        if len(top_points) > 1:
            top_points_arr = np.array(top_points)
            # for width
            max_half_wdith = np.max(np.abs(top_points_arr[:, 0] - mid_points[0]))
            half_roi_width = int(roi_width * w_ratio)
            if max_half_wdith > half_roi_width:
                roi_width = int((max_half_wdith + 5) / w_ratio)
            # for height
            max_half_height = np.max(np.abs(top_points_arr[:, 1] - mid_points[1]))
            third_roi_height = int(roi_height * (1 - h_ratio))
            if max_half_height > third_roi_height:
                roi_height = int((max_half_height + 3) / (1 - h_ratio))

        # 生成roi坐标
        half_roi_width = int(roi_width * w_ratio)
        third_roi_height = int(roi_height * h_ratio)
        roi_x1 = max(0, mid_points[0] - half_roi_width)
        roi_y1 = max(0, mid_points[1] - third_roi_height)
        roi_x2 = roi_x1 + roi_width
        if roi_x2 > width:
            roi_x2 = width
            roi_x1 = roi_x2 - roi_width
        roi_y2 = roi_y1 + roi_height
        if roi_y2 > height:
            roi_y2 = height
            roi_y1 = height - roi_height

        roi = [int(roi_y1), int(roi_x1), int(roi_y2 - roi_y1), int(roi_x2 - roi_x1)]

        return roi

    def _draw_segmap(self, lane_points, hw, reverse=True):
        """
        :param lane_points: lane points
        :param hw: image height and width
        :return: segmap
        """
        segmap = np.zeros((hw[0], hw[1], 3), dtype=np.uint8)
        if len(lane_points) <= 0:
            return segmap
        lane_points = np.array(lane_points)
        lane_width_px = hw[0] // 100 + 1
        reverse_lane_points = np.array(lane_points[:, ::-1], np.int32)
        if reverse == False:
            reverse_lane_points = np.array(lane_points, np.int32)
        segmap = cv2.polylines(segmap, np.int_([reverse_lane_points]), False, (1, 1, 1), lane_width_px)
        return segmap

    def _fast_hist(self, a, b, n):
        # Calculate confusion matrix
        k = (a >= 0) & (a < n)
        return np.bincount(n * a[k].astype(int) + b[k], minlength=n ** 2).reshape(n, n)


    def _is_same_lane_segmap(self, tar_segmap, src_segmap, thre=0.2):
        """
        :param tar_segmap: target segmap
        :param src_segmap: source segmap
        :return: True if same lane
        """
        hist = self._fast_hist(tar_segmap.flatten(), src_segmap.flatten(), 2)
        hist[0, :] = 0  # Ignore outlier
        # per-class IU
        alpha = 1e-8
        numerator = np.diag(hist)
        denominator = hist.sum(1) + hist.sum(0) - np.diag(hist)
        numerator_noBg = np.delete(numerator, 0, axis=0)
        denominator_noBg = np.delete(denominator, 0, axis=0)
        iu = numerator_noBg / (denominator_noBg + alpha)

        if iu[0] > thre:
            return True
        return False

    def _merge_roi_prediction(self, multi_roi_lanes, pred_hw, merge_hw):
        '''
        merge roi lane predictions
        :param roi_lanes: lanes, box, seg_prob
        :param merge_hw: merge height and width
        :return:
        '''

        def is_same_lane(tar_points, src_points, size_hw):
            # tar_map = np.zeros(size_hw, np.int)
            # src_map = np.zeros(size_hw, np.int)
            tar_points_int = np.array(tar_points, np.int).tolist()
            src_points_int = np.array(src_points, np.int).tolist()
            inlane_cnt = 0
            for pt in src_points_int:
                if pt in tar_points_int:
                    inlane_cnt += 1
            # print('inlane_cnt: ' + str(inlane_cnt))
            if inlane_cnt > 5:
                return tar_points + src_points
            else:
                return tar_points

        def interpolate_into_merge_plane(points, scale, offset):
            scale_h, scale_w = scale[0], scale[1]
            offset_y, offset_x = offset[0], offset[1]
            scaled_points = []
            for p in points:
                scaled_points.append([p[0] * scale_h + offset_y, p[1] * scale_w + offset_x])
            return scaled_points

        def find_nearest_point(roi_max_y, roi_max_index, cur_points, merge_points, find_ratio=0.7, early_stop_pixel=2):
            nearest_y = roi_max_y
            nearest_index = roi_max_index
            nearest_dis = sys.maxsize
            near_pixel_thre = 10
            find_length = int(len(cur_points) * find_ratio)

            for i in range(1, find_length):
                cur_y = cur_points[-i][0]
                cur_x = cur_points[-i][1]
                for j in range(len(merge_points)):
                    merge_y = merge_points[j][0]
                    merge_x = merge_points[j][1]

                    # skip remote point
                    if abs(merge_y - cur_y) > near_pixel_thre:
                        continue

                    dis = math.sqrt((merge_x - cur_x) ** 2 + (merge_y - cur_y) ** 2)
                    if dis < nearest_dis:
                        nearest_dis = dis
                        nearest_y = cur_y
                        nearest_index = -i

                if nearest_dis < early_stop_pixel:
                    break

            return nearest_y, nearest_index

        def matching_lane(merge_lane, merge_box, cur_lane, cur_box, pred_hw, merge_hw):
            pred_h, pred_w = pred_hw[0], pred_hw[1]
            merge_h, merge_w = merge_hw[0], merge_hw[1]
            merge_points = merge_lane['points']

            # cur lane points interpolate into the merge plane
            scale_h = merge_h / pred_h
            scale_w = merge_w / pred_w
            offset_y = (cur_box[0] - merge_box[0]) * (pred_h / merge_box[2]) * (merge_h / pred_h)
            offset_x = (cur_box[1] - merge_box[1]) * (pred_w / merge_box[3]) * (merge_w / pred_w)
            cur_points = interpolate_into_merge_plane(cur_lane['points'], (scale_h, scale_w), (offset_y, offset_x))

            if False:
                merge_points = is_same_lane(merge_points, cur_points, merge_hw)
                merge_lane['points'] = merge_points
                return merge_lane

            mer_segmap = self._draw_segmap(merge_points, merge_hw)
            cur_segmap = self._draw_segmap(cur_points, merge_hw)
            # cv2.imwrite('mer.png', np.array(mer_segmap * 255, np.uint8))
            # cv2.imwrite('cur.png', np.array(cur_segmap * 255, np.uint8))
            if self._is_same_lane_segmap(mer_segmap, cur_segmap):
                # replace the same height coor with samll roi

                cur_points_sort = sorted(cur_points, key=lambda x: x[0])
                roi_max_index = -1
                roi_max_y = cur_points_sort[-1][0]
                roi_max_y, roi_max_index = find_nearest_point(roi_max_y, roi_max_index, cur_points_sort, merge_points)
                new_points = cur_points_sort.copy()[:roi_max_index]
                for pt in merge_points:
                    if pt[0] > roi_max_y:
                        new_points.append(pt)
                new_points_sort = sorted(new_points, key=lambda x: x[0])
                merge_lane['points'] = new_points_sort
                return merge_lane, True
            else:
                return merge_lane, False

        merge_lanes = multi_roi_lanes[0][0]
        merge_box = multi_roi_lanes[0][1]
        # merge_seg = multi_roi_lanes[0][2]
        for l in range(len(merge_lanes)):
            m_lane = merge_lanes[l]
            m_lane['points'] = interpolate_into_merge_plane(m_lane['points'],
                                                            (merge_hw[0] / pred_hw[0], merge_hw[1] / pred_hw[1]),
                                                            (merge_box[0], merge_box[1]))
            for i in range(1, len(multi_roi_lanes)):
                cur_lanes = multi_roi_lanes[i][0]
                cur_box = multi_roi_lanes[i][1]
                # cur_seg = multi_roi_lanes[i][2]
                for c_lane in cur_lanes:
                    m_lane, match_flag = matching_lane(m_lane, merge_box, c_lane, cur_box, pred_hw, merge_hw)
                    if match_flag:
                        break

            merge_lanes[l] = m_lane

        if False:
            # Filter point to only one point in each row
            for l in range(len(merge_lanes)):
                m_lane = merge_lanes[l]
                filter_points = filter_merge_points(m_lane['points'], merge_hw)
                m_lane['points'] = filter_points
                merge_lanes[l] = m_lane

        return merge_lanes


    def _get_img_type_color_vpy(self, vp_model, img, transform_img, vanish_point_transform_to_net, device):
        '''
        Use lane model to predict segmap, type, color and vp
        '''
        img_h, img_w = img.shape[0], img.shape[1]

        img = transform_img({'img': img})['img']
        x = vanish_point_transform_to_net({'img': img})['img'].to(device)
        x.unsqueeze_(0)

        seg_pred, type_pred, color_pred, vp_pred, roadedge_pred = vp_model(x)

        # For Lane seg
        # out_seg = seg_pred.max(dim=1)[1]
        seg_pred = torch.softmax(seg_pred, dim=1)
        seg_pred = seg_pred.detach().cpu().numpy()
        seg = seg_pred[0]
        seg = np.transpose(seg, (1, 2, 0))
        seg = cv2.resize(seg, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        seg_map = np.argmax(seg, axis=2)

        # For Roadedge seg
        roadedge_pred = torch.softmax(roadedge_pred, dim=1)
        roadedge_pred = roadedge_pred.detach().cpu().numpy()
        roadedge = roadedge_pred[0]
        roadedge = np.transpose(roadedge, (1, 2, 0))
        roadedge = cv2.resize(roadedge, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        roadedge_map = np.argmax(roadedge, axis=2)
        # cv2.imwrite('roadege.png', np.array(roadedge_map * 100, np.uint8))

        # For Lane class
        type_pred = torch.softmax(type_pred, dim=1)
        type_pred = type_pred.detach().cpu().numpy()
        type_pred = type_pred[0]
        type_pred = np.transpose(type_pred, (1, 0))
        type_re = np.argmax(type_pred, axis=1)

        # For Lane class
        color_pred = torch.softmax(color_pred, dim=1)
        color_pred = color_pred.detach().cpu().numpy()
        color_pred = color_pred[0]
        color_pred = np.transpose(color_pred, (1, 0))
        color_re = np.argmax(color_pred, axis=1)

        # For vp
        vp_pred = vp_pred.detach().cpu().numpy()[0]
        vp_y_ratio = vp_pred[1]

        vpy = int(img_h * vp_y_ratio)

        return seg_map, type_re, color_re, vpy, roadedge_map



class GetTransImageDict(object):
    """Get image dict"""

    def __init__(self, img_w=1024, img_h=640, cut_height=128, mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True):
        self.img_w = img_w
        self.img_h = img_h
        self.cut_height = cut_height

        img_norm_cfg = dict(
            mean=mean, std=std, to_rgb=to_rgb)

        self.data_transforms_read = Compose([
            LoadImageFromFile()
        ])
        self.data_transforms = Compose([
            Normalize(**img_norm_cfg),
            Pad(size_divisor=32),
            ToTensor(keys=['img']),
        ])

    def __call__(self, img_path):
        img_data = dict(img_filename=img_path)
        results = self.data_transforms_read(img_data)

        if 'filename' in results:
            results['filename'] = results['filename'].replace('/', ',')

        # Cut_height, Resize
        if 'img' in results:
            img = results['img']
            cut_height = int(img.shape[0] * (self.cut_height / 1920))
            img_org = img[cut_height:, :, :]
            img = cv2.resize(img_org, (self.img_w, self.img_h))

            org_h, org_w = img_org.shape[:2]
            new_h, new_w = img.shape[:2]
            w_scale = new_w / org_w
            h_scale = new_h / org_h
            scale_factor = np.array([w_scale, h_scale, w_scale, h_scale], dtype=np.float32)

            results['img'] = img
            results['img_shape'] = img.shape
            results['pad_shape'] = img.shape
            results['ori_shape'] = img_org.shape
            results['image_offset'] = np.array([0, cut_height])
            results['scale_factor'] = scale_factor

        # Normal, Pad, ToTensor
        img_data = self.data_transforms(results)

        if 'img' in img_data:
            img_data['img'] = img_data['img'].unsqueeze(0)

        # Img_metas
        if 'img_metas' in img_data:
            img_data['img_metas'] = [img_data['img_metas']]

        return img_data



