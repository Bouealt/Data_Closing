import cv2
import numpy as np
import os
import json


def visualize_lanes(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for file in os.listdir(input_folder):
        if file.endswith('.mp4'):
            video_path = os.path.join(input_folder, file)
            json_path = os.path.splitext(video_path)[0] + '.parsed.json'

            # 检查 JSON 文件是否存在
            if not os.path.exists(json_path):
                print(f"JSON file not found for {file}")
                continue

            # 读取 JSON 数据
            with open(json_path, 'r') as f:
                data = json.load(f)
            annotations = data['extractor_results']['det_condlstr_extractor']

            # 打开视频
            cap = cv2.VideoCapture(video_path)
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 或 'XVID'，根据系统支持
            out_file = os.path.join(output_folder, 'output_' + file)
            out = cv2.VideoWriter(out_file, fourcc, fps, (frame_width, frame_height))

            frame_index = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # 检查是否超出 annotations 索引
                if frame_index >= len(annotations):
                    print(f"Warning: Frame index {frame_index} exceeds annotations length for {file}")
                    break

                # 获取当前帧的车道线数据
                current_annotation = annotations[frame_index]
                lanes = current_annotation.get('lane_annotations', [])

                # 绘制车道线
                for lane in lanes:
                    points = lane.get('points', [])
                    if len(points) < 2:
                        continue

                    # 转换为整数坐标
                    pts = np.array([(int(x), int(y)) for x, y in points], dtype=np.int32).reshape((-1, 1, 2))

                    # 根据 label 设置颜色
                    label = lane.get('label', -1)
                    if label == 0:
                        color = (255, 0, 0)  # Blue
                    elif label == 1:
                        color = (0, 255, 0)  # Green
                    elif label == 2:
                        color = (0, 0, 255)  # Red
                    elif label == 3:
                        color = (255, 255, 0)  # Cyan
                    else:
                        color = (255, 255, 255)  # White for unknown labels

                    # 绘制车道线
                    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)

                # 写入输出视频
                out.write(frame)
                frame_index += 1

            # 释放资源
            cap.release()
            out.release()
            print(f"Processed {file} with {frame_index} frames.")


def main():
    # Replace these with your actual input and output paths
    input_path = '/liuzhuo/reps/data/test_vlm_0618'
    output_path = '/liuzhuo/reps/visualisation'

    visualize_lanes(input_path, output_path)


if __name__ == '__main__':
    main()
