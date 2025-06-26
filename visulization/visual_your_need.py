import os
import json
import cv2
import argparse
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Any


class Visualizer:
    def __init__(self, input_path, output_path):
        self.input_path = input_path
        self.output_path = output_path
        self.iou_threshold = 0.7  # IoU阈值
        self.visualize_options = {
            'small_model': False,
            'large_model': False,
            'lanes': False,
            'cipv_errors': False,
            'pedestrian_vehicle_errors': False
        }

    def set_options(self, **kwargs):
        for key in kwargs:
            if key in self.visualize_options:
                self.visualize_options[key] = kwargs[key]

    def load_json_data(self, video_base):
        """统一加载JSON数据"""
        data = {}
        # 加载检测结果
        json_path = os.path.join(self.input_path, f"{video_base}.parsed.json")
        with open(json_path, 'r') as f:
            parsed_data = json.load(f)

        data['detection_small'] = parsed_data.get('parsed_headers', {}).get('det_header_parser', [])
        data['detection_large'] = parsed_data.get('extractor_results', {}).get('gdino_det_extractor', [])
        data['lanes'] = parsed_data.get('extractor_results', {}).get('lane_ensemble_extractor', [])

        # 加载过滤结果
        filter_path = os.path.join(self.input_path, f"{video_base}.filters.json")
        if os.path.exists(filter_path):
            with open(filter_path, 'r') as f:
                filter_data = json.load(f)
                # 创建帧索引到过滤结果的映射
                data['cipv_filter_map'] = {}
                data['object_filter_map'] = {}

                cipv_filter = filter_data.get('cipv_consistency_filter', {})
                data['cipv_filter_map'] = cipv_filter.get('have_cipv_consistency', False)
                # 目标一致性过滤结果
                obj_filter = filter_data.get('object_consistency_filter', {})
                data['object_filter_map'] = obj_filter.get('have_object_consistency', False)

        return data

    def extract_cipv_detections(self, det_roi_list: List[Dict]) -> Tuple[List[List[float]], List[str], List[Dict]]:
        """提取CIPV检测结果并保留原始数据"""
        boxes, classes, raw_detections = [], [], []

        for det_roi in det_roi_list:
            # 判断是否为CIPV目标
            is_cipv = str(det_roi.get("is_cipv", "")).lower()
            if is_cipv != 'true':
                continue

            cls_name = det_roi.get("cls_name", "").lower()
            x, y, w, h = det_roi["x"], det_roi["y"], det_roi["w"], det_roi["h"]

            boxes.append([x, y, x + w, y + h])  # 转换为[x1,y1,x2,y2]格式
            classes.append(cls_name)
            raw_detections.append(det_roi)

        return boxes, classes, raw_detections

    def extract_pedestrian_vehicle_detections(self, det_roi_list: List[Dict]) -> Tuple[
        List[List[float]], List[str], List[Dict]]:
        """提取行人和车辆检测结果"""
        boxes, classes, raw_detections = [], [], []

        for det_roi in det_roi_list:
            cls_name = det_roi.get("cls_name", "").lower()
            if cls_name not in ['person', 'car']:
                continue

            x, y, w, h = det_roi["x"], det_roi["y"], det_roi["w"], det_roi["h"]

            boxes.append([x, y, x + w, y + h])
            classes.append(cls_name)
            raw_detections.append(det_roi)

        return boxes, classes, raw_detections

    def calculate_iou_matrix(self, boxes1: List[List[float]], boxes2: List[List[float]]) -> np.ndarray:
        """计算IoU矩阵"""
        if not boxes1 or not boxes2:
            return np.array([])

        boxes1 = np.array(boxes1)
        boxes2 = np.array(boxes2)

        # 计算交集坐标
        x1 = np.maximum(boxes1[:, 0, None], boxes2[:, 0])
        y1 = np.maximum(boxes1[:, 1, None], boxes2[:, 1])
        x2 = np.minimum(boxes1[:, 2, None], boxes2[:, 2])
        y2 = np.minimum(boxes1[:, 3, None], boxes2[:, 3])

        # 计算面积
        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

        # 计算IoU
        union = area1[:, None] + area2 - inter
        return np.where(union > 0, inter / union, 0.0)

    def find_mismatches(self, small_boxes: List[List[float]], small_classes: List[str],
                        large_boxes: List[List[float]], large_classes: List[str]) -> Dict[int, str]:
        """查找不匹配的检测框及其原因"""
        mismatch_reasons = {}

        if not small_boxes or not large_boxes:
            # 如果任一模型没有检测结果，所有小模型检测都是不匹配
            for i in range(len(small_boxes)):
                mismatch_reasons[i] = "No detection in large model"
            return mismatch_reasons

        # 计算IoU矩阵
        iou_matrix = self.calculate_iou_matrix(small_boxes, large_boxes)

        # 类别匹配矩阵
        class_match = np.array([sc == lc for sc in small_classes for lc in large_classes]).reshape(
            len(small_classes), len(large_classes))

        # 找到有效匹配（同时满足IoU和类别）
        valid_matches = (iou_matrix >= self.iou_threshold) & class_match

        # 标记未匹配的检测框
        for i in range(len(small_boxes)):
            if not np.any(valid_matches[i]):
                # 检查是否有位置匹配但类别不匹配的情况
                position_matches = iou_matrix[i] >= self.iou_threshold
                if np.any(position_matches):
                    mismatch_reasons[i] = "Class mismatch"
                else:
                    mismatch_reasons[i] = "Position mismatch"

        return mismatch_reasons

    def visualize_mismatches(self, frame: np.ndarray, small_detections: List[Dict],
                             large_detections: List[Dict], mismatch_reasons: Dict[int, str]) -> np.ndarray:
        """可视化不匹配的检测框"""
        # 绘制大模型检测结果（绿色）
        for det in large_detections:
            x, y, w, h = det['x'], det['y'], det['w'], det['h']
            cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)

            label = f"{det.get('cls_name', 'Unknown')} {det.get('score', 0.0):.2f}"
            cv2.putText(frame, label, (int(x), int(y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 绘制小模型不匹配的检测结果
        for i, reason in mismatch_reasons.items():
            if i < len(small_detections):
                det = small_detections[i]
                x, y, w, h = det['x'], det['y'], det['w'], det['h']

                # 根据不匹配原因选择颜色
                if reason == "Position mismatch":
                    color = (0, 0, 255)  # 红色
                elif reason == "Class mismatch":
                    color = (0, 165, 255)  # 橙色
                else:
                    color = (255, 0, 255)  # 紫色

                cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), color, 3)

                label = f"{det.get('cls_name', 'Unknown')} {det.get('score', 0.0):.2f} ({reason})"
                cv2.putText(frame, label, (int(x), int(y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return frame

    def visualize_detections(self, frame, detections, is_small_model=True, draw_cipv=True):
        """可视化检测结果"""
        for det in detections:
            # 跳过非CIPV目标（当draw_cipv为True时）
            if draw_cipv and not det.get('is_cipv', False):
                continue

            # 确定颜色
            if det.get('is_cipv', False):
                color = (0, 0, 255)  # CIPV红色
            elif det.get('cls_name') == 'person':
                color = (255, 0, 0)  # 行人蓝色
            elif det.get('cls_name') == 'car':
                color = (0, 255, 0)  # 车辆绿色
            else:
                color = (255, 255, 0)  # 其他黄色

            # 绘制矩形框
            cv2.rectangle(
                frame,
                (int(det['x']), int(det['y'])),
                (int(det['x'] + det['w']), int(det['y'] + det['h'])),
                color,
                2
            )

            # 添加标签
            label = f"{det.get('cls_name', 'Unknown')} {det.get('score', 0):.2f}"
            cv2.putText(
                frame,
                label,
                (int(det['x']), int(det['y'] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        return frame

    def visualize_lane_diff(self, frame, lane_data):
        """车道线可视化"""
        for lane in lane_data.get('lane_annotations', []):
            points = lane.get('points', [])
            if len(points) < 2:
                continue

            pts = np.array([(int(x), int(y)) for x, y in points], dtype=np.int32).reshape(-1, 1, 2)
            label = lane.get('label', -1)

            # 颜色映射
            color_map = {
                0: (255, 0, 0),  # 蓝色
                1: (0, 255, 0),  # 绿色
                2: (0, 0, 255),  # 红色
                3: (255, 255, 0)  # 青色
            }

            cv2.polylines(frame, [pts], False, color_map.get(label, (255, 255, 255)), 2)
        return frame

    def visualize_cipv_errors(self, frame, small_dets, large_dets):
        """CIPV误检可视化"""

        # 提取CIPV检测结果
        small_boxes, small_classes, small_raw = self.extract_cipv_detections(small_dets)
        large_boxes, large_classes, large_raw = self.extract_cipv_detections(large_dets)

        # 找到不匹配的检测
        mismatch_reasons = self.find_mismatches(small_boxes, small_classes, large_boxes, large_classes)

        # 如果有不匹配项，进行可视化
        if mismatch_reasons:
            frame = self.visualize_mismatches(frame, small_raw, large_raw, mismatch_reasons)

        return frame

    def visualize_pedestrian_vehicle_errors(self, frame, small_dets, large_dets):
        """行人车辆误检可视化"""

        # 提取行人车辆检测结果
        small_boxes, small_classes, small_raw = self.extract_pedestrian_vehicle_detections(small_dets)
        large_boxes, large_classes, large_raw = self.extract_pedestrian_vehicle_detections(large_dets)

        # 找到不匹配的检测
        mismatch_reasons = self.find_mismatches(small_boxes, small_classes, large_boxes, large_classes)

        # 如果有不匹配项，进行可视化
        if mismatch_reasons:
            frame = self.visualize_mismatches(frame, small_raw, large_raw, mismatch_reasons)

        return frame

    def create_output_writers(self, video_file, fps, width, height, cipv_filter_map, object_filter_map):
        """为每种可视化类型创建单独的输出视频写入器"""
        output_writers = []
        options = self.visualize_options

        # 定义每种可视化的输出配置
        output_configs = []

        if options['small_model']:
            output_configs.append({
                'suffix': 'small_model',
                'type': 'small_model',
                'description': 'Small model detections'
            })

        if options['large_model']:
            output_configs.append({
                'suffix': 'large_model',
                'type': 'large_model',
                'description': 'Large model detections'
            })

        if options['lanes']:
            output_configs.append({
                'suffix': 'lanes',
                'type': 'lanes',
                'description': 'Lane lines'
            })

        if  cipv_filter_map and options['cipv_errors']:
            output_configs.append({
                'suffix': 'cipv_errors',
                'type': 'cipv_errors',
                'description': 'CIPV errors'
            })

        if object_filter_map and options['pedestrian_vehicle_errors']:
            output_configs.append({
                'suffix': 'pv_errors',
                'type': 'pedestrian_vehicle_errors',
                'description': 'Pedestrian/Vehicle errors'
            })

        # 创建输出目录
        os.makedirs(self.output_path, exist_ok=True)

        # 初始化视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        for config in output_configs:
            output_file = os.path.join(
                self.output_path,
                f"{os.path.splitext(video_file)[0]}_{config['suffix']}.mp4"
            )
            writer = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
            output_writers.append({
                'writer': writer,
                'config': config
            })

        return output_writers

    def process_video(self, video_file):
        """处理单个视频文件"""
        video_base = os.path.splitext(video_file)[0]
        video_path = os.path.join(self.input_path, video_file)

        # 加载数据
        data = self.load_json_data(video_base)

        # 获取检测结果
        detection_map_small = {d['frame_id']: d for d in data['detection_small']}
        detection_map_large = {d['frame_id']: d for d in data['detection_large']}

        # 获取车道线数据
        lane_annotations = data['lanes']

        # 获取过滤结果
        cipv_filter_map = data['cipv_filter_map']
        object_filter_map = data['object_filter_map']

        # 初始化视频读写器
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"无法打开视频 {video_file}")
            return

        width, height = int(cap.get(3)), int(cap.get(4))
        fps = cap.get(5)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 创建输出视频写入器
        output_writers = self.create_output_writers(video_file, fps, width, height, cipv_filter_map, object_filter_map)
        if not output_writers:
            print("未配置任何输出视频")
            return

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 当前帧的检测结果
            current_small = detection_map_small.get(frame_idx, {})
            current_large = detection_map_large.get(frame_idx, {})

            # 当前帧的检测框
            small_dets = current_small.get('det_roi', [])
            large_dets = current_large.get('det_roi', [])

            # 为每种可视化类型生成独立的视频帧
            for out_info in output_writers:
                config = out_info['config']
                output_frame = frame.copy()

                # 根据可视化类型应用对应的可视化
                if config['type'] == 'small_model':
                    output_frame = self.visualize_detections(
                        output_frame, small_dets, is_small_model=True, draw_cipv=False
                    )

                elif config['type'] == 'large_model':
                    output_frame = self.visualize_detections(
                        output_frame, large_dets, is_small_model=False, draw_cipv=False
                    )

                elif config['type'] == 'lanes':
                    if frame_idx < len(lane_annotations):
                        output_frame = self.visualize_lane_diff(
                            output_frame, lane_annotations[frame_idx]
                        )

                elif cipv_filter_map and config['type'] == 'cipv_errors':

                    output_frame = self.visualize_cipv_errors(
                        output_frame, small_dets, large_dets
                    )

                elif object_filter_map and config['type'] == 'pedestrian_vehicle_errors':

                    output_frame = self.visualize_pedestrian_vehicle_errors(
                        output_frame, small_dets, large_dets
                    )

                # 写入对应的视频文件
                out_info['writer'].write(output_frame)

            frame_idx += 1

            # 进度提示
            if frame_idx % 100 == 0:
                print(f"处理 {video_file}: 帧 {frame_idx}/{total_frames}")

        # 释放资源
        cap.release()
        for out_info in output_writers:
            out_info['writer'].release()

        print(f"完成处理 {video_file}，共 {frame_idx} 帧")
        print(f"生成了 {len(output_writers)} 个独立的可视化视频文件")


def main():
    parser = argparse.ArgumentParser(description='Video Visualization Tool')
    parser.add_argument('--input', required=True, help='Input directory path')
    parser.add_argument('--output', required=True, help='Output directory path')
    parser.add_argument('--small_model', action='store_true', help='Visualize small model detections')
    parser.add_argument('--large_model', action='store_true', help='Visualize large model detections')
    parser.add_argument('--lanes', action='store_true', help='Visualize lane lines')
    parser.add_argument('--cipv_errors', action='store_true', help='Visualize CIPV errors')
    parser.add_argument('--pv_errors', action='store_true', help='Visualize pedestrian/vehicle errors')

    args = parser.parse_args()

    visualizer = Visualizer(args.input, args.output)
    visualizer.set_options(
        small_model=args.small_model,
        large_model=args.large_model,
        lanes=args.lanes,
        cipv_errors=args.cipv_errors,
        pedestrian_vehicle_errors=args.pv_errors
    )

    # 处理目录下所有视频
    for file in os.listdir(args.input):
        if file.endswith('.mp4'):
            visualizer.process_video(file)


if __name__ == '__main__':
    main()
"""使用方法
python visual_all.py --input /liuzhuo/reps/old_new_map --output /liuzhuo/reps/data_closing/visulization --small_model --large_model --lanes --cipv_errors --pv_errors
"""