import math
import os
from random import shuffle
import tqdm
import numpy as np
import cv2
from scipy.interpolate import InterpolatedUnivariateSpline

from .modelfitting import fit_lane_curve
from .lane_fitting import LaneFit
from .lane_line_filter import filter_lf_bin, remove_consecutive_duplicates

# load lane fitter
lane_fitter = LaneFit(w_scale=1.0, h_scale = 1.0, top_height=0)

def is_select_center(segLabel):
    if np.sum(segLabel == 6) > 0:
        return True
    return False


def ransac_fitting(fitting_pts, img_input_h, img_input_w, thre=10):
    ############# The x and y is exchanged #################
    fitting_pts = np.array(fitting_pts) # (y, x)
    X = fitting_pts[:, 0] # np.expand_dims(fitting_pts[:, 0], 1)    # switch x and y
    y = fitting_pts[:, 1] # np.expand_dims(fitting_pts[:, 1], 1)

    min_X = X.min()
    max_X = X.max()
    if abs(img_input_h - max_X) < int(img_input_h*0.08):
        max_X = img_input_h

    # # define regression
    # regr = LinearRegression()
    # if abs(max_X - min_X) > 300:
    #     quadratic = PolynomialFeatures(degree=2)
    # else:
    #     quadratic = PolynomialFeatures(degree=1)
    # X_quad = quadratic.fit_transform(X)


    # Use the different gap
    if img_input_h - min_X > int(img_input_h * 0.1):
        vertcal_len = (img_input_h - min_X) // 2
        step1 = int(img_input_h * 0.03)
        step2 = int(img_input_h * 0.06)
        X_fit1 = np.arange(min_X, min_X + vertcal_len, step1)[:, np.newaxis]
        max_fit1 = X_fit1[-1][0]
        X_fit2 = np.arange(max_fit1, max_X, step2)[:, np.newaxis]
        X_end = np.array([[max_X]], np.float32)
        X_fit = np.concatenate([X_fit1, X_fit2, X_end], axis=0)
        X_fit = X_fit[::-1, :]  # Reverse
    else:
        step1 = int(img_input_h * 0.03)
        X_fit1 = np.arange(min_X, max_X, step1)[:, np.newaxis]
        X_end = np.array([[max_X]], np.float32)
        X_fit = np.concatenate([X_fit1, X_end], axis=0)
        X_fit = X_fit[::-1, :]  # Reverse

    # Fit points
    model_estimate = fit_lane_curve(X, y, thre=thre)
    if model_estimate is None:
        return None

    # the predict results
    y_quad_fit = model_estimate[0][0] * X_fit * X_fit + model_estimate[1][0] * X_fit + model_estimate[2][0]

    index = np.where(y_quad_fit > 0)    # eval the x > 0
    y_quad_fit = y_quad_fit[index]
    X_fit = X_fit[index]

    index = np.where(y_quad_fit < img_input_w)  # eval the x < width
    y_quad_fit = y_quad_fit[index]
    X_fit = X_fit[index]

    points = np.concatenate([np.expand_dims(y_quad_fit, 1),
                             np.expand_dims(X_fit, 1)], axis=1)

    return (np.array(points, np.int32), model_estimate)

    # regr = regr.fit(X_quad, y)
    # y_quad_fit = regr.predict(quadratic.fit_transform(X_fit))
    # quadratic_r2_score = r2_score(y, regr.predict(X_quad))
    # coef = regr.coef_
    #
    # # Fit percent more than threshold
    # if quadratic_r2_score > 0.95:
    #     index = np.where(y_quad_fit > 0)    # eval the x > 0
    #     y_quad_fit = y_quad_fit[index]
    #     X_fit = X_fit[index]
    #
    #     index = np.where(y_quad_fit < img_input_w)  # eval the x < width
    #     y_quad_fit = y_quad_fit[index]
    #     X_fit = X_fit[index]
    #
    #     # Use the vertical gap to filter points
    #
    #
    #     points = np.concatenate([np.expand_dims(y_quad_fit, 1),
    #                              np.expand_dims(X_fit, 1)], axis=1)
    #
    #     return (np.array(points, np.int32), regr.coef_)
    # else:
    #     return None

def show_lane_points(fitting_pts, img_hw, name=None, img=None, reverse=False):

    if img is not None:
        assert img.shape[0] == img_hw[0] or img.shape[1] == img_hw[1], "The input height and width are not same with input image!"
        fit_img = img
    else:
        fit_img = np.zeros((img_hw[0], img_hw[1], 3), np.uint8)

    # for p in fitting_pts:
    #     if reverse:
    #         fit_img = cv2.circle(fit_img, (int(p[1]), int(p[0])), radius=4, color=(0, 255, 0), thickness=-1)
    #     else:
    #         fit_img = cv2.circle(fit_img, (int(p[0]), int(p[1])), radius=4, color=(0, 255, 0), thickness=-1)

    for p in range(1, len(fitting_pts)):
        if reverse:
            fit_img = cv2.line(fit_img, (int(fitting_pts[p-1][1]), int(fitting_pts[p-1][0])), (int(fitting_pts[p][1]), int(fitting_pts[p][0])), color=(0, 255, 255), thickness=1)
        else:
            fit_img = cv2.line(fit_img, (int(fitting_pts[p - 1][0]), int(fitting_pts[p - 1][1])),
                               (int(fitting_pts[p][0]), int(fitting_pts[p][1])), color=(0, 255, 255), thickness=1)

    if name is None:
        cv2.imwrite('pt.png', fit_img)
    else:
        cv2.imwrite('tmp/' + name + '.jpg', fit_img)
    aaa = 1

def search_lane_points(seg_label, img=None, w_scale=1.0, h_scale=1.0, top_height=0, img_input_h=1080, img_input_w=1920):
    imh, imw = seg_label.shape[0], seg_label.shape[1]

    lanes = []
    lane_num = 6
    has_center = False
    for lane_idx in [2, 3, 6]: # lane id
        # Crop
        locations = np.where(seg_label == lane_idx)
        cors = np.concatenate([np.expand_dims(locations[0], 1),
                               np.expand_dims(locations[1], 1)], axis=1)  # h, w
        if len(cors) <= 1:
            continue
        min_y = max(0, np.min(cors[:, 0]))
        max_y = min(imh - 1, np.max(cors[:, 0]))

        vertical_len1 = int(img_input_h * 0.05)
        vertical_len2 = int(img_input_h * 0.25)

        if (max_y - min_y) < vertical_len1:    # vertical length more than 30
            if (max_y - min_y) < vertical_len2:
                continue
            else:
                if (lane_idx == 2 or lane_idx == 3 or lane_idx == 6):   # L R CENTER
                    continue

        # Collect foreground points
        fitting_pts = []

        for _y in range(min_y + 1, max_y):
            # Obtain the x number of row
            row = cors[cors[:, 0] == _y][:, 1]
            # Compute average point of the row

            if row.shape[0] == 0:
                fitting_pts.clear()
                continue

            _avg_x = row[len(row) // 2] # np.sum(row) // row.shape[0]
            # Compute average point of the row
            _avg_x = min(max(0, _avg_x), imw - 1)

            # point in original image
            ori_y = _y * h_scale + top_height
            ori_x = _avg_x * w_scale
            # Add points
            fitting_pts.append([ori_y, ori_x])

        if len(fitting_pts) < 10:
            continue

        # show_lane_points(fitting_pts, (img_input_h, img_input_w), img, reverse=True)

        # fitting line
        fitting_results = ransac_fitting(fitting_pts, img_input_h, img_input_w)
        if fitting_results is not None:
            lane_points = fitting_results[0]
            coef = fitting_results[1]
            if math.fabs(coef[0][0]) > 0.04:
                return True
            # if math.fabs(coef[0][0]) > 0.04:
            #     show_lane_points(lane_points.tolist(), (img_input_h, img_input_w), img)
            # lane = {}
            # lane['label'] = lane_idx
            # lane['points'] = lane_points.tolist()
            # lane['coef'] = coef
            # lanes.append(lane)
            #
            # if len(lane['points']) < 2:
            #     continue
            #
            # if lane_idx == 6:
            #     has_center = True

    return False

############################################# LaneDet Model #######################################################
def compute_image_bound_coor(sample_ys, extrap_ys, extrap, img_w):
    '''
    Use the slope and bias to compute image edge coornidate
    :param sample_ys:
    :param extrap_ys:
    :param extrap:
    :param img_w:
    :return:
    '''
    if extrap_ys.shape[0] > 0:
        # points outside of the images, compute the left and right boundar
        k = extrap[0]
        b = extrap[1]
        if k > 0:   # right lane
            bound_y = ((img_w - 1) - b) / k
            bound_y = min(sample_ys[0], bound_y - 1)
            bound_x = k * bound_y + b
            bound_x = min(img_w - 1, bound_x)
            return (bound_x, bound_y)
        elif k < 0: # left lane
            bound_y = (0 - b) / k
            bound_y = min(sample_ys[0], bound_y - 1)
            bound_x = k * bound_y + b
            bound_x = max(0, bound_x)
            return (bound_x, bound_y)
        else:
            return None
    else:
        return None

def insert_into_xs_ys(bound_point, extrap_xs, sample_ys):
    '''
    Insert the bounding point to xs and ys
    :param bound_point:
    :param extrap_xs:
    :param sample_ys:
    :return:
    '''
    bound_x = bound_point[0]
    bound_y = bound_point[1]
    sample_length = min(extrap_xs.shape[0]+1, sample_ys.shape[0])   # left one point to cover more boundary case
    for i in range(sample_length):
        if sample_ys[i] < bound_y:
            if i >= extrap_xs.shape[0]:
                extrap_xs = np.insert(extrap_xs, i, bound_x)
                sample_ys = np.insert(sample_ys, i, bound_y)
            else:
                extrap_xs[i] = bound_x
                sample_ys[i] = bound_y
            break
    return extrap_xs, sample_ys

def sample_lane(points, sample_ys, img_w, stretch_px=0):
    '''
    Extend lane to the bottom of the image
    :param points:
    :param sample_ys:
    :param img_w:
    :param stretch_px: toward up or down pixel
    :return:
    '''
    # sort lane points by Y (bottom to top of the image)
    points = sorted(points, key=lambda x: -x[1])
    # this function expects the points to be sorted
    points = np.array(points)
    if not np.all(points[1:, 1] < points[:-1, 1]):
        re = points[1:, 1] < points[:-1, 1]
        print(points)
        print(re)
        raise Exception('Annotaion points have to be sorted')
    x, y = points[:, 0], points[:, 1]

    # interpolate points inside domain
    assert len(points) > 1
    interp = InterpolatedUnivariateSpline(y[::-1], x[::-1], k=min(3, len(points) - 1))
    domain_min_y = y.min() + stretch_px
    domain_max_y = y.max()
    sample_ys_inside_domain = sample_ys[(sample_ys >= domain_min_y) & (sample_ys <= domain_max_y)]
    # assert len(sample_ys_inside_domain) > 0
    if len(sample_ys_inside_domain) == 0:
        a = 1
    interp_xs = interp(sample_ys_inside_domain)

    # extrapolate lane to the bottom of the image with a straight line using the 2 points closest to the bottom
    if len(points) > 10:
        two_closest_points = points[:10]
        extrap = np.polyfit(two_closest_points[:, 1], two_closest_points[:, 0], deg=1)
        extrap_ys = sample_ys[sample_ys > domain_max_y]
        extrap_xs = np.polyval(extrap, extrap_ys)
        # use the slope and bias to compute image edge coornidate
        bound_point = compute_image_bound_coor(sample_ys, extrap_ys, extrap, img_w)
        if bound_point is not None:
            # Insert the bounding point to xs and ys
            extrap_xs, sample_ys = insert_into_xs_ys(bound_point, extrap_xs, sample_ys)
        # insert
        all_xs = np.hstack((extrap_xs, interp_xs))
    else:
        two_closest_points = points[:3]
        extrap = np.polyfit(two_closest_points[:, 1], two_closest_points[:, 0], deg=1)
        all_xs = interp_xs

    # separate between inside and outside points
    inside_mask = (all_xs >= 0) & (all_xs < img_w)
    xs_inside_image = all_xs[inside_mask]
    xs_outside_image = all_xs[~inside_mask]

    return xs_outside_image, xs_inside_image, sample_ys, extrap

def get_fixed_distance_sample_ys(points, img_input_h, fixed_distance=30, adjust_ratio=0.5):
    '''
    从图像的每个点的底部到顶部获取固定距离的样本ys
    :param points: 图像点的列表
    :param img_input_h: 图像输入高度
    :param fixed_distance: 固定距离，默认为30
    :param adjust_ratio: 调整比例(y采样值依次递减，最大递减到50%)，默认为0.5, 值越大，采样越密集
    :return: 符合条件的样本ys列表
    '''
    results_ys = []

    # 在每个点的底部到顶部生成样本ys
    sample_ys = []
    _y = img_input_h - 1
    step_y = 1
    while _y > 0:
        sample_ys.append(_y)
        _y -= step_y
    sample_ys = np.sort(np.array(sample_ys))[::-1]

    # 按照Y坐标从底部到顶部对车道点进行排序
    points = sorted(points, key=lambda x: -x[1])
    # 该函数期望点是排序好的
    points = np.array(points)
    if not np.all(points[1:, 1] < points[:-1, 1]):
        raise Exception('注释点必须是排序好的')
    x, y = points[:, 0], points[:, 1]

    # 在域内进行插值点
    assert len(points) > 1
    interp = InterpolatedUnivariateSpline(y[::-1], x[::-1], k=min(3, len(points) - 1))
    domain_min_y = y.min()
    domain_max_y = y.max()
    sample_ys_inside_domain = sample_ys[(sample_ys >= domain_min_y) & (sample_ys <= domain_max_y)]
    # 断言(len(sample_ys_inside_domain) > 0)
    if len(sample_ys_inside_domain) == 0:
        y = img_input_h - 1
        step_y = fixed_distance
        while y > 0:
            results_ys.append(y)
            y -= step_y
    else:
        interp_xs = interp(sample_ys_inside_domain)
        point_dict = {}
        bot_y = int(domain_max_y)
        top_y = int(domain_min_y)
        height = math.fabs(bot_y - top_y)
        for i in range(len(sample_ys_inside_domain)):
            ys = int(sample_ys_inside_domain[i])
            if ys not in point_dict:
                point_dict[ys] = interp_xs[i]

        # Add top y
        results_ys.append(top_y)
        # Add bottom y
        results_ys.append(bot_y)

        # Find y coordinates
        y = bot_y
        last_y = bot_y
        last_x = point_dict[y]
        while y >= top_y:
            y -= 1
            adjust_distance = fixed_distance - (fixed_distance * adjust_ratio) * (math.fabs(y - bot_y) / height)
            if y in point_dict:
                dis = math.sqrt((last_y - y)**2 + (last_x - point_dict[y])**2)
                if dis > adjust_distance:
                    results_ys.append(y)
                    last_y = y
                    last_x = point_dict[y]
    return results_ys


def assign_lane_location(lane_annotations):
    '''
    Use slope to assign lane locations
    :param lane_annotations:
    :return:
    '''
    # center lane slope threshold
    vertical_k_thre = 0.1
    left_lane_k = []
    right_lane_k = []
    for i in range(len(lane_annotations)):
        if lane_annotations[i]['label'] == 6 or lane_annotations[i]['label'] == 7:  # skip left and right roadedge
            continue
        k, b = lane_annotations[i]['coeff']
        if math.fabs(k) < vertical_k_thre:
            lane_annotations[i]['label'] = 5    # center
            continue
        if k < 0:
            left_lane_k.append((k, i))
        else:
            right_lane_k.append((k, i))

    left_lane_k = sorted(left_lane_k, key=lambda k: k[0], reverse=True)
    for i in range(len(left_lane_k)):
        if i == 0:
            lane_annotations[left_lane_k[i][1]]['label'] = 1  # left
        elif i == 1:
            lane_annotations[left_lane_k[i][1]]['label'] = 0  # left left
        else:
            lane_annotations[left_lane_k[i][1]]['label'] = 12  # left lanes

    right_lane_k = sorted(right_lane_k, key=lambda k: k[0], reverse=False)
    for i in range(len(right_lane_k)):
        if i == 0:
            lane_annotations[right_lane_k[i][1]]['label'] = 2  # right
        elif i == 1:
            lane_annotations[right_lane_k[i][1]]['label'] = 3  # right right
        else:
            lane_annotations[right_lane_k[i][1]]['label'] = 13  # left lanes

    # STOP lane: TODO
    return lane_annotations

def compute_lane_lateral_distance(lane_annotations):
    '''
    Compute lane lateral distance
    :param lane_annotations:
    :return:
    '''
    for i in range(len(lane_annotations)):
        if 'lateral_distance' in lane_annotations[i]:
            continue
        lane_dict = lane_fitter.fit_one_lane(lane_annotations[i]['points'])
        if len(lane_dict) == 1:
            lateral_distance = lane_dict[0]['coeff'][3][0]
            lane_annotations[i]['lateral_distance'] = lateral_distance
    return lane_annotations

def assign_lane_location_by_slope_lateral_distance(lane_annotations):
    '''
    Use slope and lateral distance to assign lane locations
    :param lane_annotations:
    :return:
    '''
    # center lane slope threshold
    vertical_k_thre = 0.1
    lateral_distance_thre = 1.5
    left_lane_k = []
    right_lane_k = []
    for i in range(len(lane_annotations)):
        if lane_annotations[i]['label'] == 6 or lane_annotations[i]['label'] == 7:  # skip left and right roadedge
            continue
        k, b = lane_annotations[i]['coeff']
        if math.fabs(k) < vertical_k_thre:
            previous_label = lane_annotations[i]['label']
            lane_annotations[i]['label'] = 5  # center
            if 'lateral_distance' in lane_annotations[i]:
                if math.fabs(lane_annotations[i]['lateral_distance']) > lateral_distance_thre:
                    lane_annotations[i]['label'] = previous_label
                else:
                    continue
            else:
                continue
        if k < 0:
            left_lane_k.append((k, i))
        else:
            right_lane_k.append((k, i))

    left_lane_k = sorted(left_lane_k, key=lambda k: k[0], reverse=True)
    left_idx = -1
    leftleft_idx = -1
    leftlanes_idx = -1
    for i in range(len(left_lane_k)):
        if i == 0:
            lane_annotations[left_lane_k[i][1]]['label'] = 1  # left
            left_idx = left_lane_k[i][1]
        elif i == 1:
            lane_annotations[left_lane_k[i][1]]['label'] = 0  # left left
            leftleft_idx = left_lane_k[i][1]
        else:
            lane_annotations[left_lane_k[i][1]]['label'] = 12  # left lanes
            if leftlanes_idx != -1:
                leftlanes_idx = left_lane_k[i][1]

    right_idx = -1
    rightright_idx = -1
    rightlanes_idx = -1
    right_lane_k = sorted(right_lane_k, key=lambda k: k[0], reverse=False)
    for i in range(len(right_lane_k)):
        if i == 0:
            lane_annotations[right_lane_k[i][1]]['label'] = 2  # right
            right_idx = right_lane_k[i][1]
        elif i == 1:
            lane_annotations[right_lane_k[i][1]]['label'] = 3  # right right
            rightright_idx = right_lane_k[i][1]
        else:
            lane_annotations[right_lane_k[i][1]]['label'] = 13  # left lanes
            if rightlanes_idx != -1:
                rightlanes_idx = right_lane_k[i][1]

    ############### lateral_distance optimize lane labels ###############
    if left_idx != -1 and leftleft_idx != -1:
        if 'lateral_distance' in lane_annotations[left_idx] and 'lateral_distance' in lane_annotations[leftleft_idx]:
            if math.fabs(lane_annotations[left_idx]['lateral_distance']) > math.fabs(lane_annotations[leftleft_idx]['lateral_distance']):
                lane_annotations[left_idx]['label'] = 0
                lane_annotations[leftleft_idx]['label'] = 1

    if leftleft_idx != -1 and leftlanes_idx != -1:
        if 'lateral_distance' in lane_annotations[leftleft_idx] and 'lateral_distance' in lane_annotations[leftlanes_idx]:
            if math.fabs(lane_annotations[leftleft_idx]['lateral_distance']) > math.fabs(lane_annotations[leftlanes_idx]['lateral_distance']):
                lane_annotations[leftleft_idx]['label'] = 12
                lane_annotations[leftlanes_idx]['label'] = 0

    if right_idx != -1 and rightright_idx != -1:
        if 'lateral_distance' in lane_annotations[right_idx] and 'lateral_distance' in lane_annotations[rightright_idx]:
            if math.fabs(lane_annotations[right_idx]['lateral_distance']) > math.fabs(lane_annotations[rightright_idx]['lateral_distance']):
                lane_annotations[right_idx]['label'] = 3
                lane_annotations[rightright_idx]['label'] = 2

    if rightright_idx != -1 and rightlanes_idx != -1:
        if 'lateral_distance' in lane_annotations[rightright_idx] and 'lateral_distance' in lane_annotations[rightlanes_idx]:
            if math.fabs(lane_annotations[rightright_idx]['lateral_distance']) > math.fabs(lane_annotations[rightlanes_idx]['lateral_distance']):
                lane_annotations[rightright_idx]['label'] = 13
                lane_annotations[rightlanes_idx]['label'] = 3

    # STOP lane: TODO
    return lane_annotations

def lane_curve_level(lane_anno, thre=20):
    k, b = lane_anno['coeff']
    lane_points = np.array(lane_anno['points'])
    fit_x = k * lane_points[:, 1] + b
    err = np.abs(fit_x - lane_points[:, 0])
    inlier_count = np.count_nonzero(err < thre)
    percent = inlier_count / len(lane_points)
    if percent > 0.8:
        return 0    # straight lane
    elif percent > 0.6:
        return 1
    elif percent > 0.4:
        return 2
    else:
        return 3

def delete_abnormal_lane(lane_annotations, s_shape_near_num=7, s_shape_pixel_thre=30):
    '''
    Use rules to delete abnormal lanes
    :param lane_annotations:
    :return:
    '''
    filted_lane_annotations = []
    for lane_anno in lane_annotations:
        delete_cur_lane_flag = False

        imageWidth = lane_anno['imageWidth']
        # lane_curve_degree = lane_curve_level(lane_anno) # 0: stright lane, 1 < 2 < 3: curbe degree
        # if lane_curve_degree == 1:
        #     s_shape_near_num = 4
        #     s_shape_pixel_thre = 20
        # if lane_curve_degree == 2 or lane_curve_degree == 3:
        #     s_shape_near_num = 3
        #     s_shape_pixel_thre = 30

        left_direction_flag = False
        right_direction_flag = False
        if lane_anno['label'] in [0, 1, 12, 6]:
            left_direction_flag = True
        if lane_anno['label'] in [2, 3, 13, 7]:
            right_direction_flag = True

        # Delete the 'S' shape lanes
        lane_points = lane_anno['points']
        last_x = lane_points[0][0]
        points_que = [lane_points[0]]
        for p in range(1, len(lane_points)):
            cur_x = lane_points[p][0]
            gap = cur_x - last_x

            if abs(gap) > imageWidth // 2:                              # 1.half the width pixel
                delete_cur_lane_flag = True
            if left_direction_flag and gap < -imageWidth // 3:          # 2. 1/3 image width in left_lanes
                delete_cur_lane_flag = True
            if right_direction_flag and gap > imageWidth // 3:          # 2. 1/3 image width in right_lanes
                delete_cur_lane_flag = True

            if delete_cur_lane_flag:
                break
            points_que.append(lane_points[p])
            if len(points_que) >= s_shape_near_num:
                last_x = points_que[0][0]
                x_gaps = []
                pos_gap_cnt = 0
                neg_gap_cnt = 0
                big_gap_cnt = 0
                for i in range(1, len(points_que)):
                    cur_x = points_que[i][0]
                    gap = cur_x - last_x
                    last_x = cur_x
                    x_gaps.append(gap)

                    # gap direction count
                    if gap < -s_shape_pixel_thre:
                        neg_gap_cnt += 1
                    if gap > s_shape_pixel_thre:
                        pos_gap_cnt += 1
                    if abs(gap) > s_shape_pixel_thre:
                        big_gap_cnt += 1

                # maintain the queue length
                points_que.pop(0)

                if pos_gap_cnt >= 2 and neg_gap_cnt >= 2 \
                        and big_gap_cnt >= 4:                               # 3. 'S' shape of local lane
                    delete_cur_lane_flag = True

                # early break
                if delete_cur_lane_flag:
                    break

        # keep the lane or not
        if delete_cur_lane_flag == False:
            filted_lane_annotations.append(lane_anno)
        else:
            pass

    return filted_lane_annotations

def polylane_optimize_sample_points(xs_outside_image, xs_inside_image, offsets_ys, sample_points, threshold=10, desired_percent=0.95):
    '''
    Use polyfit to opeimize the sampled lane points
    :param xs_outside_image:
    :param xs_inside_image:
    :param offsets_ys:
    :param sample_points:
    :return:
    '''
    # extrap = np.polyfit(np.array(fitting_pts)[:, 1], np.array(fitting_pts)[:, 0], deg=3)
    xs_image = np.hstack((xs_outside_image, xs_inside_image))
    extrap = np.polyfit(offsets_ys[:len(xs_outside_image) + len(xs_inside_image)],
                        xs_image[:len(xs_outside_image) + len(xs_inside_image)], deg=3)

    sample_points_arr = np.array(sample_points)
    candidate_ys = sample_points_arr[:, 1]
    candidate_xs = extrap[0] * candidate_ys * candidate_ys * candidate_ys + \
                        extrap[1] * candidate_ys * candidate_ys + extrap[2] * candidate_ys + extrap[3]

    err = np.abs(candidate_xs - sample_points_arr[:, 0])
    # the farther away the threshold is smaller
    pt_num = candidate_ys.shape[0]
    if pt_num < 10:
        factor = 1.0
    elif pt_num >= 10 and pt_num < 20:
        factor = 1.5
    elif pt_num >= 20 and pt_num < 30:
        factor = 1.75
    else:
        factor = 2.0
    factor = 1.0
    thresholds = np.linspace(threshold, threshold / factor, num=pt_num, endpoint=True)
    inlier_count = np.count_nonzero(err < thresholds)

    # check the model
    percent_fit = inlier_count / pt_num
    if percent_fit > desired_percent:
        candidate_points = np.concatenate([np.expand_dims(candidate_xs, 1),
                                     np.expand_dims(candidate_ys, 1)], axis=1)
        candidate_points = np.array(candidate_points, np.int).tolist()
        return candidate_points

    return sample_points

def lane_points_filter(fitting_pts, top_pt_y, img_input_h, img_input_w, stretch_px):
    '''
    Filter the lane points
    :param fitting_pts:
    :param top_pt_y:
    :param img_input_h:
    :return:
    '''
    offsets_ys = [ys for ys in range(int(top_pt_y), img_input_h - 1, 1)]
    offsets_ys = np.array(offsets_ys)
    offsets_ys = np.sort(offsets_ys)[::-1]

    # sample lane points
    xs_outside_image, xs_inside_image, offsets_ys, coeff = sample_lane(fitting_pts, offsets_ys, img_input_w, stretch_px)
    xs_outside_len = len(xs_outside_image)
    sample_points = []
    for k in range(len(xs_inside_image)):
        lane_x, lane_y = xs_inside_image[k], offsets_ys[xs_outside_len + k]
        sample_points.append([int(lane_x), int(lane_y)])

    sample_points_arr = np.array(sample_points)
    try:
        filter_points = filter_lf_bin(sample_points_arr)
        # Limit in the image plane
        filter_points = filter_points[filter_points[:, 0] >= 0]
        filter_points = filter_points[filter_points[:, 0] < img_input_w]
        filter_points = filter_points[filter_points[:, 1] >= 0]
        filter_points = filter_points[filter_points[:, 1] < img_input_h]

        filter_points = remove_consecutive_duplicates(filter_points).tolist()
    except:
        # return fitting_pts
        return remove_consecutive_duplicates(sample_points_arr).tolist()

    return filter_points

def fit_lane_points(lanes, img=None, name=None, scale_hw=(2.66666, 4.0), top_left_point=(120, 0), label_hw=(90, 160), img_input_hw=(360, 640), stretch_px=0, roadedge_flag=False):
    '''
    Fit lane point according to the lane detection method
    :param lanes:
    :param img:
    :param name:
    :param scale_hw:
    :param top_left_point:
    :param label_hw:
    :param img_input_hw:
    :param roadedge_flag:
    :return:
    '''
    lane_annotations = []
    label_h, label_w = label_hw[0], label_hw[1]
    img_input_h, img_input_w = img_input_hw[0], img_input_hw[1]
    h_scale, w_scale = scale_hw[0], scale_hw[1]
    top_height, left_width = top_left_point[0], top_left_point[1]

    ################# Sample points ###################
    for lane in lanes:
        cors = np.array(lane['points'], np.int32)
        if len(cors) <= 3:
            continue
        min_y = max(0, np.min(cors[:, 0]))
        max_y = min(label_h - 1, np.max(cors[:, 0]))

        vertical_len = int(label_h * 0.05)

        # vertical length more than threshold
        if (max_y - min_y) < vertical_len:
            continue

        # Collect foreground points
        fitting_pts = []

        for _y in range(min_y, max_y, 1):

            # Obtain the x number of row
            row = cors[cors[:, 0] == _y][:, 1]
            # Compute average point of the row

            if row.shape[0] == 0:
                continue

            _avg_x = row[len(row) // 2] # np.sum(row) // row.shape[0]
            # Compute average point of the row
            _avg_x = min(max(0, _avg_x), label_w - 1)

            # point in original image
            ori_y = _y * h_scale + top_height
            ori_x = _avg_x * w_scale + left_width
            # Add points
            fitting_pts.append([ori_x, ori_y])

        if len(fitting_pts) < 3:
            continue

        if False:
            show_lane_points(fitting_pts, (img_input_h, img_input_w), name, img, reverse=False)

        ################# lane settings #################
        y = img_input_h - 1 - top_height
        top_y = 0
        offsets_ys = []
        # Middle lane use less point to annotate
        bottom_pt_x = fitting_pts[-1][0]
        top_pt_y = fitting_pts[0][1]
        offsets_ys.append(top_pt_y)

        ################# old sequence #####################
        if False:
            if bottom_pt_x > (int)(img_input_w * 0.333) and bottom_pt_x < (int)(img_input_w * 0.666):
                if img_input_h - top_height < 300:
                    factor = (img_input_h - top_height) // 7
                elif img_input_h - top_height < 400:
                    factor = (img_input_h - top_height) // 8
                elif img_input_h - top_height < 500:
                    factor = (img_input_h - top_height) // 9
                elif img_input_h - top_height < 600:
                    factor = (img_input_h - top_height) // 10
                elif img_input_h - top_height < 700:
                    factor = (img_input_h - top_height) // 11
                elif img_input_h - top_height < 800:
                    factor = (img_input_h - top_height) // 12
                elif img_input_h - top_height < 900:
                    factor = (img_input_h - top_height) // 13
                elif img_input_h - top_height < 1000:
                    factor = (img_input_h - top_height) // 14
                else:
                    factor = (img_input_h - top_height) // 15
            else:
                if img_input_h - top_height < 300:
                    factor = (img_input_h - top_height) // 7
                elif img_input_h - top_height < 400:
                    factor = (img_input_h - top_height) // 8
                elif img_input_h - top_height < 500:
                    factor = (img_input_h - top_height) // 9
                elif img_input_h - top_height < 600:
                    factor = (img_input_h - top_height) // 10
                elif img_input_h - top_height < 700:
                    factor = (img_input_h - top_height) // 11
                elif img_input_h - top_height < 800:
                    factor = (img_input_h - top_height) // 12
                elif img_input_h - top_height < 900:
                    factor = (img_input_h - top_height) // 13
                elif img_input_h - top_height < 1000:
                    factor = (img_input_h - top_height) // 14
                else:
                    factor = (img_input_h - top_height) // 15   # big is big gap

            while y > top_y:
                offsets_ys.append(y + top_height)
                step_y = (y - factor) * (y - factor) / (factor * factor) + 1
                # control the min step gap
                if img_input_h - top_height < 300:
                    step_y = min(max(step_y, 6), 30)
                elif img_input_h - top_height < 500:
                    step_y = min(max(step_y, 8), 30)
                elif img_input_h - top_height < 800:
                    step_y = min(max(step_y, 10), 30)
                else:
                    step_y = min(max(step_y, 12), 30)
                y -= step_y

        ################# lane line filter #####################
        filter_fitting_pts = lane_points_filter(fitting_pts, top_pt_y, img_input_h, img_input_w, stretch_px)
        if False:
            show_lane_points(filter_fitting_pts, (img_input_h, img_input_w), name, img, reverse=False)

        ################# New sequence #####################
        offsets_ys = get_fixed_distance_sample_ys(filter_fitting_pts, img_input_h, fixed_distance=80, adjust_ratio=0.8)
        # offsets_ys = [ys for ys in range(int(top_pt_y), img_input_h, 1)]
        offsets_ys = np.array(offsets_ys)
        offsets_ys = np.sort(offsets_ys)[::-1]

        # sample lane points
        xs_outside_image, xs_inside_image, offsets_ys, coeff = sample_lane(filter_fitting_pts, offsets_ys, img_input_w, stretch_px)
        xs_outside_len = len(xs_outside_image)
        sample_points = []
        for k in range(len(xs_inside_image)):
            lane_x, lane_y = xs_inside_image[k], offsets_ys[xs_outside_len + k]
            sample_points.append([int(lane_x), int(lane_y)])

        if False:
            show_lane_points(sample_points, (img_input_h, img_input_w), name, img, reverse=False)

        # Use polyfit to opeimize the sampled lane points
        if False:
            sample_points = polylane_optimize_sample_points(xs_outside_image, xs_inside_image, offsets_ys, sample_points, threshold=3)

        if False:
            show_lane_points(sample_points, (img_input_h, img_input_w), name, img, reverse=False)

        # ransac fitting line
        if False:
            reverse_fitting_pts = [pt[::-1] for pt in fitting_pts]
            fitting_results = ransac_fitting(reverse_fitting_pts, img_input_h, img_input_w, thre=12)
            if fitting_results is not None:
                lane_points = fitting_results[0]
                coef = fitting_results[1]
                show_lane_points(lane_points.tolist(), (img_input_h, img_input_w), None, img.copy(), reverse=False)

        ################# Save one lane annotation json to list #################
        lane_anno = {}
        lane_anno['imageHeight'] = img_input_h
        lane_anno['imageWidth'] = img_input_w
        if 'label' not in lane:
            lane_anno['label'] = 1
        else:
            lane_anno['label'] = lane['label']
        lane_anno['points'] = sample_points
        if len(sample_points) < 2:
            continue
        lane_anno['coeff'] = coeff
        lane_anno['type'] = lane['type']
        lane_anno['color'] = lane['color']
        if 'singledouble' not in lane:
            lane_anno['singledouble'] = 1
            if lane_anno['type'] in [3, 4, 5, 6]:   # 3=双虚线,4=双实线,5=本虚外实,6=本实外虚
                lane_anno['singledouble'] = 2
        else:
            lane_anno['singledouble'] = lane['singledouble']

        lane_annotations.append(lane_anno)

    ################## compute lane lateral distance ##################
    lane_annotations = compute_lane_lateral_distance(lane_annotations)

    ##################  use slope and lateral distance to assign lane locations #################
    lane_annotations = assign_lane_location_by_slope_lateral_distance(lane_annotations)

    # ##################  use slope to assign lane locations #################
    # lane_annotations = assign_lane_location(lane_annotations)

    ##################  use rules to delete lanes #################
    if True:
        lane_annotations = delete_abnormal_lane(lane_annotations)

    # If has the roadege case
    if roadedge_flag:
        for lane_anno in lane_annotations:
            if lane_anno['label'] == 0 or lane_anno['label'] == 1 or lane_anno['label'] == 12:
                lane_anno['label'] = 6  # left curb
            elif  lane_anno['label'] == 2 or lane_anno['label'] == 3 or lane_anno['label'] == 13:
                lane_anno['label'] = 7  # right curb
            else:
                lane_anno['label'] = 7  # right curb
            lane_anno['type'] = 8
            lane_anno['color'] = 0
            lane_anno['singledouble'] = 0

    return lane_annotations

if __name__ == '__main__':
    # roadcdxtype = 0-LL, 1-L, 2-R, 3-RR, 4-STOP, 5-CENTER, 6-L_CURB, 7-R_CURB, 8-L_SEPARATE, 9-L_MERGE, 10-R_SEPARATE, 11-R_MERGE, 12-L_LANES, 13-R_LANES
    # prop_kind5_1 = 车道线类型,1,Lanetype,1=单虚线,2=单实线,3=双虚线,4=双实线,5=本虚外实,6=本实外虚,7=减速菱形与实线结合,8=道路边缘,0=unknown
    # prop_kind5_2 = 车道线单双,1,Lanesingledouble,0=unknown,1=单线,2=双线
    # prop_kind5_3 = 车道线颜色,1,Lanecolor,0=unknown,1=白线,2=黄线
    print("Finished!")



