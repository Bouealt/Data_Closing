import math
import random
import cv2
import sys
import numpy as np


class LaneFit(object):
    def __init__(self, w_scale=1.0, h_scale=1.0, top_height=0.0):

        self.w_scale = w_scale
        self.h_scale = h_scale
        self.top_height = top_height

        self.lane_type_num = 8
        self.ransac_inlier_thres = 0.1				# 0.1m
        self.minNumPoint = 8						# minimum number to fit a curve
        self.ransac_max_iters = 20

        self.ransac_early_stop_ratio = 0.95
        self.ransac_good_lane_ratio = 0.6			# 0.666f;

        self.quadratic_length_thre = 8.0			# 10m, 20m, use the linear or quadratic curve to fit
        self.quadratic_width_thre = 0.5			    # 5m
        self.lane_width_thre_left = -12.0			# -7.0 the threshold of lane width
        self.lane_width_thre_right = 12.0			# 7.0 the threshold of lane width

        self.intrinsic_matrix = [[721.8177, 0, 319.500], [0, 721.7833, 179.500], [0, 0, 1.0]]    # 6mm camera
        self.camera_height = 1.38
        self.ldw_theta = 0.0

        # Sample
        self.max_longitudinal_distance = 80.0		# vertical max distance
        self.min_longitudinal_distance = 0.0		# vertical min distance
        self.horizontal_distance = 50.0				# horizontal max distance

        self.max_sample_height = 60.0				# sample points y distance
        self.max_sample_width = 2.5				    # two near sample points distance

        self.minSampleNum = 8						# minimum number to sample point
    def img2world(self, u, v):
        fx = self.intrinsic_matrix[0][0]
        fy = self.intrinsic_matrix[1][1]
        u0 = self.intrinsic_matrix[0][2]
        v0 = self.intrinsic_matrix[1][2]
        H = self.camera_height

        xw = (fy*H*(u0 - u)) / (fx * (v0 - v)*math.cos(self.ldw_theta) + fx*fy*math.sin(self.ldw_theta));
        yw = (H*((v0 - v)*math.sin(self.ldw_theta) - fy*math.cos(self.ldw_theta))) / ((v0 - v)*math.cos(self.ldw_theta) + fy*math.sin(self.ldw_theta));
        return xw, yw

    def sample_uv_points(self, lane_map):
        lane_map_height = lane_map.shape[0]
        lane_map_width = lane_map.shape[1]

        y = lane_map_height - 1
        top_y = int(lane_map_height * 0.1)
        step_y = 1
        uv_points = [[] for _ in range(self.lane_type_num)]

        while (y > top_y):
            row_uv_points = [[] for _ in range(self.lane_type_num)]
            for x in range(0, lane_map_width):
                value = lane_map[y][x]
                if (value == 1 or value == 2 or value == 3 or value == 4 or value == 6):
                    row_uv_points[value - 1].append(x)
            for v_idx in range(0, len(row_uv_points)):
                if (len(row_uv_points[v_idx]) > 0):
                    middle_index = len(row_uv_points[v_idx]) // 2
                    uv_points[v_idx].append((row_uv_points[v_idx][middle_index], y))

            step_y = (int)((y - 7) * (y - 7) / 4900 + 1)
            y = y - step_y

        return uv_points

    def uv_convert_xy(self, uv_points):
        xy_points = [[] for _ in range(self.lane_type_num)]
        for i in range(0, len(uv_points)):
            for pt in uv_points[i]:
                x, y = self.img2world(pt[0] * self.w_scale, pt[1] * self.h_scale + self.top_height)
                if (y < self.min_longitudinal_distance or y > self.max_longitudinal_distance or
                        math.fabs(x) > self.horizontal_distance):
                    continue
                if (len(xy_points[i]) < self.minSampleNum or y < self.max_sample_height or
                        math.fabs(x - xy_points[i][-1][0]) < self.max_sample_width):
                    xy_points[i].append((x, y))

        return xy_points
    def ransac_fitting(self, sample_pts):
        coeff = np.zeros((4, 1), dtype=np.float64)
        selected_xy_points = []
        percent_fit = 0.0

        if len(sample_pts) < self.minNumPoint:
            return coeff, selected_xy_points, percent_fit

        max_y = sample_pts[0][1]
        min_y = sample_pts[-1][1]
        lane_length = max_y - min_y
        lane_width = math.fabs(sample_pts[0][0] - sample_pts[-1][0])
        half_ransac_inters = (int)(self.ransac_max_iters / 2)
        three_quarter_ransac_inters = (int)(self.ransac_max_iters / 4 * 3)

        n_size = len(sample_pts)
        max_inliers = 0
        min_residual = sys.float_info.max
        if False:#(lane_length < self.quadratic_length_thre and lane_width < self.quadratic_width_thre):
            a = 1
        else:
            # Choose sample point
            q1 = 0
            q2 = 0
            q3 = 0

            # Split the length of lane to 3 part
            for i in range(0, n_size):
                cur_y = sample_pts[i][1] - min_y
                if (cur_y >= (lane_length * 0.6)):
                    q1 += 1
                if (cur_y >= (lane_length * 0.3) and cur_y < (lane_length * 0.6)):
                    q2 += 1
                if (cur_y >= (lane_length * 0.0) and cur_y < (lane_length * 0.3)):
                    q3 += 1

            if (q3 > (n_size // 3)):
                q3 = n_size // 3

            if (q1 == 0 or q2 == 0 or q3 == 0):
                q1 = n_size // 3
                q2 = n_size // 3
                q3 = n_size // 3

            quadratic_AA = np.zeros((3, 3), dtype=np.float64)
            quadratic_BB = np.zeros((3, 1), dtype=np.float64)
            quadratic_AA_pinv = np.zeros((3, 3), dtype=np.float64)
            best_quadratic_coeff = np.zeros((3, 1), dtype=np.float64)

            # make sample data
            for i in range(0, self.ransac_max_iters):
                k = [0, 0, 0]
                k[0] = random.randint(0, q1 - 1)
                k[1] = random.randint(q1, q1 + q2 - 1)
                k[2] = random.randint(n_size - q3, n_size - 1)

                for j in range(0, 3):
                    quadratic_AA[j][0] = sample_pts[k[j]][1] * sample_pts[k[j]][1]
                    quadratic_AA[j][1] = sample_pts[k[j]][1]
                    quadratic_AA[j][2] = 1.0

                    quadratic_BB[j][0] = sample_pts[k[j]][0]

                cv2.invert(quadratic_AA, quadratic_AA_pinv, cv2.DECOMP_LU)
                tmp_quadratic_coeff = np.dot(quadratic_AA_pinv, quadratic_BB)

                c0 = tmp_quadratic_coeff[0][0]
                c1 = tmp_quadratic_coeff[1][0]
                c2 = tmp_quadratic_coeff[2][0]

                num_inliers = 0
                residual = 0
                for i in range(0, n_size):
                    x_tmp = sample_pts[i][1] * sample_pts[i][1] * c0 + sample_pts[i][1] * c1 + c2

                    ransac_inlier_thres_level = self.ransac_inlier_thres
                    if (sample_pts[i][1] > 20 and sample_pts[i][1] <= 50):
                        ransac_inlier_thres_level = self.ransac_inlier_thres * 2
                    if (sample_pts[i][1] > 50):
                        ransac_inlier_thres_level = self.ransac_inlier_thres * 4
                    if math.fabs(x_tmp - sample_pts[i][0]) <= ransac_inlier_thres_level:
                        num_inliers += 1
                    residual = math.fabs(x_tmp - sample_pts[i][0])

                if (num_inliers > max_inliers or (num_inliers == max_inliers and residual < min_residual)):
                    best_quadratic_coeff = tmp_quadratic_coeff
                    max_inliers = num_inliers
                    min_residual = residual

                if (max_inliers > self.ransac_early_stop_ratio * n_size):
                    break
            # Assign Coeff
            coeff[0][0] = 0.0
            coeff[1][0] = best_quadratic_coeff[0][0]
            coeff[2][0] = best_quadratic_coeff[1][0]
            coeff[3][0] = best_quadratic_coeff[2][0]

        percent_fit = (float)(max_inliers / n_size)
        if (percent_fit > self.ransac_good_lane_ratio):
            if (coeff[3][0] >= self.lane_width_thre_left and coeff[3][0] <= self.lane_width_thre_right):
                for i in range(0, n_size):
                    x_tmp = sample_pts[i][1] * sample_pts[i][1] * sample_pts[i][1] * coeff[0][0] + \
                            sample_pts[i][1] * sample_pts[i][1] * coeff[1][0] + \
                            sample_pts[i][1] * coeff[2][0] + \
                            coeff[3][0]

                    ransac_inlier_thres_level = self.ransac_inlier_thres
                    if (sample_pts[i][1] > 20 and sample_pts[i][1] <= 50):
                        ransac_inlier_thres_level = self.ransac_inlier_thres * 2
                    if (sample_pts[i][1] > 50):
                        ransac_inlier_thres_level = self.ransac_inlier_thres * 4
                    if math.fabs(x_tmp - sample_pts[i][0]) <= ransac_inlier_thres_level:
                        selected_xy_points.append((sample_pts[i][0], sample_pts[i][1]))
                if len(selected_xy_points) == 0:
                    coeff = np.zeros((4, 1), dtype=np.float64)
                    selected_xy_points = []
                    percent_fit = 0.0
            else:
                coeff = np.zeros((4, 1), dtype=np.float64)
                selected_xy_points = []
                percent_fit = 0.0
        else:
            coeff = np.zeros((4, 1), dtype=np.float64)
            selected_xy_points = []
            percent_fit = 0.0
        return coeff, selected_xy_points, percent_fit

    def fit_lane(self, mask):
        uv_points = self.sample_uv_points(mask)
        xy_points = self.uv_convert_xy(uv_points)
        xy_points = [sorted(points, key=lambda x: x[1], reverse=True) for points in xy_points]
        lane_dict = {}
        for i in range(0, self.lane_type_num):
            if (len(xy_points[i]) < self.minNumPoint):
                continue

            coeff, selected_xy_points, percent_fit = self.ransac_fitting(xy_points[i])
            if i not in lane_dict and percent_fit > self.ransac_good_lane_ratio:
                lane_dict[i] = {}
                lane_dict[i]['coeff'] = coeff
                lane_dict[i]['xy_points'] = selected_xy_points
                lane_dict[i]['percent_fit'] = percent_fit

        return lane_dict

    def fit_one_lane(self, points, scale=3.0):
        """
        :param points: 2D points
        :param scale: scale of the lane points
        :return: lane_dict
        """
        uv_points = [(p[0] / scale, p[1] / scale) for p in points]
        xy_points = self.uv_convert_xy([uv_points])
        xy_points = [sorted(points, key=lambda x: x[1], reverse=True) for points in xy_points]
        lane_dict = {}
        for i in range(0, len(xy_points)):
            if (len(xy_points[i]) < self.minNumPoint):
                continue
            coeff, selected_xy_points, percent_fit = self.ransac_fitting(xy_points[i])
            if i not in lane_dict and percent_fit > self.ransac_good_lane_ratio:
                lane_dict[i] = {}
                lane_dict[i]['coeff'] = coeff
                lane_dict[i]['xy_points'] = selected_xy_points
                lane_dict[i]['percent_fit'] = percent_fit
                return lane_dict
        return {}

if __name__=='__main__':
    print('Lane Fitting Process!')