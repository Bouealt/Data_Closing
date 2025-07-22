import os
import json
import cv2
import numpy as np


def visualize_detections(input_path, output_path):
    """
    逐帧可视化目标检测结果，考虑frame_id和详细的检测字典结构

    Args:
    input_path (str): 包含MP4文件和对应JSON文件的路径
    output_path (str): 保存可视化输出视频的路径
    """
    # 创建输出目录
    os.makedirs(output_path, exist_ok=True)

    # 查找所有MP4文件
    mp4_files = [f for f in os.listdir(input_path) if f.endswith('.mp4')]

    for mp4_file in mp4_files:
        # 构建文件路径
        mp4_path = os.path.join(input_path, mp4_file)
        parsed_json_path = os.path.join(input_path, mp4_file.replace('.mp4', '.parsed.json'))

        # 读取视频
        cap = cv2.VideoCapture(mp4_path)
        if not cap.isOpened():
            print(f"无法打开视频 {mp4_file}")
            continue

        # 获取视频属性
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


        out_small_model = cv2.VideoWriter(
            os.path.join(output_path, f'{mp4_file.replace(".mp4", "_small_model.mp4")}'),
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (width, height)
        )
        out_large_model = cv2.VideoWriter(
            os.path.join(output_path, f'{mp4_file.replace(".mp4", "_large_model.mp4")}'),
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (width, height)
        )

        # 读取检测结果
        try:
            with open(parsed_json_path, 'r') as f:
                parsed_data = json.load(f)
                small_model_detections  = parsed_data.get('parsed_headers', {}).get('det_header_parser', [])
            with open(parsed_json_path, 'r') as f:
                parsed_data = json.load(f)
                large_model_detections  = parsed_data.get('extractor_results', {}).get('det_gdino_extractor', [])
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"读取JSON文件错误 {mp4_file}: {e}")
            continue

        # 创建帧ID到检测结果的映射
        detection_map_small = {frame_det['frame_id']: frame_det for frame_det in small_model_detections}
        detection_map_large = {frame_det['frame_id']: frame_det for frame_det in large_model_detections}
        # 处理每一帧
        frame_index = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Create copies for each model visualization
            frame_small_model = frame.copy()
            frame_large_model = frame.copy()

            # 获取当前帧的检测结果（如果有）
            current_frame_det = detection_map_small.get(frame_index, {})
            current_detections = current_frame_det.get('det_roi', [])

            # 可视化检测结果
            for det in current_detections:
                # 确定颜色：CIPV为红色，其他为绿色
                color = (0, 0, 255) if det.get('is_cipv', False) else (0, 255, 0)

                # 绘制矩形框
                cv2.rectangle(
                    frame_small_model,
                    (int(det['x']), int(det['y'])),
                    (int(det['x'] + det['w']), int(det['y'] + det['h'])),
                    color,
                    2
                )

                # 添加类别名称和置信度
                label = f"{det.get('cls_name', 'Unknown')} {det.get('score', 0):.2f}"
                cv2.putText(
                    frame_small_model,
                    label,
                    (int(det['x']), int(det['y'] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            # 获取当前帧的检测结果（如果有）
            current_frame_det = detection_map_large.get(frame_index, {})
            current_detections = current_frame_det.get('det_roi', [])

            # 可视化检测结果
            for det in current_detections:
                # 确定颜色：CIPV为红色，其他为绿色
                color = (0, 0, 255) #if det.get('is_cipv', False) else (0, 255, 0)

                # 绘制矩形框
                cv2.rectangle(
                    frame_large_model,
                    (int(det['x']), int(det['y'])),
                    (int(det['x'] + det['w']), int(det['y'] + det['h'])),
                    color,
                    2
                )

                # 添加类别名称和置信度
                label = f"{det.get('clz_name', 'Unknown')} {det.get('score', 0):.2f}"
                cv2.putText(
                    frame_large_model,
                    label,
                    (int(det['x']), int(det['y'] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )


            # 写入输出视频
            out_small_model.write(frame_small_model)
            out_large_model.write(frame_large_model)

            frame_index += 1

            # 可选：打印处理进度
            if frame_index % 100 == 0:
                print(f"处理 {mp4_file}: 帧 {frame_index}/{total_frames}")

        # 释放资源
        cap.release()
        out_small_model.release()
        out_large_model.release()
        print(f"成功处理 {mp4_file}")



def main():
    # Replace these with your actual input and output paths
    input_path = '/qsjiang/dataclosing/temp/video_test_parsed'
    output_path = '/qsjiang/dataclosing/temp/output/video_test_parsed'

    visualize_detections(input_path, output_path)


if __name__ == '__main__':
    main()

