import numpy as np
import cv2
from scipy.signal import butter, filtfilt


# 一个低通滤波器
def filter_lf(seq):
    cutoff = 0.03  # 超参 表示滤波器的截止频率，这里是取低于0.03的频段
    filter_order = 5  # 超参 表示滤波器的阶数，这里是取5阶的滤波器
    b, a = butter(filter_order, cutoff, btype='low', analog=False)
    # 横纵坐标分开处理再合并
    filtered_sequence_x = filtfilt(b, a, seq[:, 0])
    filtered_sequence_y = filtfilt(b, a, seq[:, 1])
    res = np.concatenate((filtered_sequence_x.reshape(-1, 1), filtered_sequence_y.reshape(-1, 1)), axis=1)
    return np.array(res, int)


# 低通滤波器处理序列末端的点会坍缩，这里使用双向滤波
# 同一序列分别正向和反向滤波一次，分别截断最后10%的点
# top和button中间80%的部分取均值
def filter_lf_bin(seq):
    len_seq = len(seq)
    cut_len = int(len_seq * 0.1)
    top = filter_lf(seq[::-1])  # 顶部对齐
    but = filter_lf(seq)[::-1]  # 底部对齐
    avg_seq = np.zeros_like(seq)
    avg_seq[:cut_len, :] = top[:cut_len, :]  # 顶部片段使用top
    avg_seq[-cut_len:, :] = but[-cut_len:, :]  # 底部片段使用button
    avg_seq[cut_len:-cut_len, :] = (top[cut_len:-cut_len, :] + but[cut_len:-cut_len, :]) / 2.0  # 中间片段使用均值
    avg_seq = np.array(avg_seq, int)[::-1]
    return avg_seq


def duplicate_add_eps(arr, epsilon=0.00001):
    # 使用numpy的unique方法获取数组中的唯一值及其出现次数
    unique_elements, counts = np.unique(arr, return_counts=True)

    # 找出出现次数大于1的元素，这些就是重复的值
    duplicates = unique_elements[counts > 1]

    cnt = 1
    newarr = np.array(arr, np.float64)
    for i in range(len(arr)):
        if arr[i] in duplicates:
            newarr[i] += cnt * epsilon
            cnt += 1
    return np.expand_dims(newarr, 1)

def remove_consecutive_duplicates(arr):
    # 检查输入是否为二维结构
    if len(arr.shape) != 2:
        raise ValueError('Input must be a 2D array.')
    # 将二维列表转换为Numpy数组以便更高效地操作（如果输入是列表）
    if isinstance(arr, list):
        arr = np.array(arr)

    arr = sorted(arr, key=lambda x: -x[1])
    # 使用列表推导式移除连续重复项
    newarr = [arr[0]]
    for i in range(1, len(arr)):
        if arr[i][1] != arr[i - 1][1]:
            newarr.append(arr[i])
    # newarr.extend(arr[i] for i in range(1, arr.shape[0]) if arr[i][1] != arr[i - 1][1])

    points = np.array(newarr)
    if not np.all(points[1:, 1] < points[:-1, 1]):
        re = points[1:, 1] < points[:-1, 1]
        print(arr)
        print(points)
        print(re)
        raise Exception('Annotaion points have to be sorted')

    return np.array(newarr)


if __name__ == '__main__':
    # 示例
    arr = np.array([[1, 2], [3, 2], [4, 2], [5, 3], [3, 5]])
    duplicates = remove_consecutive_duplicates(arr)
    print(duplicates)

    import json

    imgp = '/mnt/workspace/wgma/PycharmProjects/CondLSTR/work_dirs/test_images/sample_20230602183304_02_04_0_0_2300211_151.jpg'
    jsonp = '/mnt/workspace/wgma/PycharmProjects/CondLSTR/work_dirs/test_images/sample_20230602183304_02_04_0_0_2300211_151.json'
    img_data = cv2.imread(imgp)
    with open(jsonp, 'r') as f:
        objs = json.load(f)['shapes']

    for line in objs:
        label = line['label']
        points = np.array(line['points'])

        try:
            filter_points = filter_lf_bin(points)
        except:
            pass
        for p_curr, p_next in zip(points[:-1], points[1:]):
            pt1 = (int(round(p_curr[0])), int(round(p_curr[1])))
            pt2 = (int(round(p_next[0])), int(round(p_next[1])))
            img_data = cv2.line(img_data, pt1, pt2, color=(0, 0, 255), thickness=3)
        for p_curr, p_next in zip(filter_points[:-1], filter_points[1:]):
            pt1 = (int(round(p_curr[0])), int(round(p_curr[1])))
            pt2 = (int(round(p_next[0])), int(round(p_next[1])))
            img_data = cv2.line(img_data, pt1, pt2, color=(0, 255, 0), thickness=3)
    cv2.imwrite(
        '/mnt/workspace/wgma/PycharmProjects/CondLSTR/work_dirs/test_images/sample_20230602183304_02_04_0_0_2300211_151.png',
        img_data)

