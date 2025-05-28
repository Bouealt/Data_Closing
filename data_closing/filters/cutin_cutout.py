from matplotlib.pyplot import box
import numpy as np
import cv2
from typing import Any, AnyStr, Optional, Dict, List
from collections import defaultdict, deque
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter

from data_closing.loader.parser import det_header_parser
from ..registry import FILTER
from .abc_filter import ABCFilter
from ..core import utils


@FILTER.register_module()
class CutinCutoutFilter:
    CLS_NAMES = [
        'car',
    ]
    def __init__(self, threshold=0.5, *args, **kwargs):
        self.threshold = threshold
        self.tracker = SimpleSortTracker(max_age=10, n_init=3)

    def apply(self, data):
        metainfo = data["metainfo"]
        parsed_headers = data["parsed_headers"]
        print(data["metainfo"]["video_file"])
        aeb_headers: Optional[List[Dict[str, Any]]] = parsed_headers.get("aeb_header_parser", None)
        det_headers = parsed_headers.get("det_header_parser", None)
        have_cut_out = False
        have_cut_in = False
        have_cutin_cutout = False
        steering_map = {}
        video_width = data["metainfo"]["raw_ai_info"]["ai_info"]["width"]
        video_height = data["metainfo"]["raw_ai_info"]["ai_info"]["height"]
        if aeb_headers:
            for header in aeb_headers:
                frame_pts = header.get("frame_pts")
                angle = header["aeb_can_information"].get("steering_wheel_angle", 0)
                if frame_pts is not None:
                    steering_map[frame_pts] = angle
        steering_values = list(steering_map.values())
        avg_steering = np.mean(np.abs(steering_values))

        if det_headers is not None:
            cipv_trajectory = self._construct_cipv_trajectory(det_headers)
            for track_id, tracks in cipv_trajectory.items():
                if len(tracks) < 2:
                    continue

                center_trajectory = np.array([
                    [t["x"] + t["w"] / 2, t["y"] + t["h"] / 2] for t in tracks
                ])
                x_coords = center_trajectory[:, 0]

                left_threshold = video_width *2 / 5
                right_threshold = video_width * 3 / 5

                start_x = x_coords[0]
                is_start_mid = right_threshold > start_x > left_threshold
                end_x = x_coords[-1]
                is_end_mid = left_threshold < end_x < right_threshold
                is_end_right = right_threshold < end_x < video_width * 4 / 5
                is_end_left = video_width / 5 < end_x < left_threshold
                if (is_start_mid and is_end_right and avg_steering <= 5) or (is_start_mid and is_end_left and avg_steering <= 5):
                    have_cut_out = True
                if is_end_mid and not is_start_mid and avg_steering <= 10:
                    have_cut_in = True
                if have_cut_in or have_cut_out:
                    have_cutin_cutout =True
                    print(have_cutin_cutout)
                    return {
                        utils.camel_to_snake(
                            self.__class__.__name__): {
                            "have_cutin_cutout": have_cutin_cutout}}
        return {
            utils.camel_to_snake(
                self.__class__.__name__): {
                "have_cutin_cutout": have_cutin_cutout}}

    def _construct_cipv_trajectory(self, det_headers):
        person_trajectory = defaultdict(list)
        for header in det_headers:
            current_frame_pedestrian = []
            for det_roi in header["det_roi"]:
                if det_roi["cls_name"].lower() in self.CLS_NAMES:
                    current_frame_pedestrian.append(det_roi)
            current_tracks = self.tracker.update(current_frame_pedestrian)  # type: ignore
            for track in current_tracks:
                if track.get("track_id") is not None:
                    person_trajectory[track["track_id"]].append(track)
        return person_trajectory


def linear_assignment(cost_matrix):
    try:
        import lap  # type: ignore
        _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
        return np.array([[y[i], i] for i in x if i >= 0])
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))


def iou_batch(bb_test, bb_gt):
    """
    From SORT: Computes IOU between two bboxes in the form [x1,y1,w,h]
    """
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 0] + bb_test[..., 2] , bb_gt[..., 0] + bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 1] + bb_test[..., 3], bb_gt[..., 1] + bb_gt[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    o = wh / (bb_test[..., 2] * bb_test[..., 3]
              + bb_gt[..., 2] * bb_gt[..., 3] - wh)
    return (o)


def convert_bbox_to_z(bbox):
    """
    Takes a bounding box in the form [x1,y1,w,w] and returns z in the form
      [x,y,s,r] where x,y is the centre of the box and s is the scale/area and r is
      the aspect ratio
    """
    w = bbox[2]
    h = bbox[3]
    x = bbox[0] + w / 2.
    y = bbox[1] + h / 2.
    s = w * h  # scale is just area
    r = w / float(h)
    return np.array([x, y, s, r]).reshape((4, 1))


def convert_x_to_bbox(x, score=None):
    """
    Takes a bounding box in the centre form [x,y,s,r] and returns it in the form
      [x1,y1,w,h] where x1,y1 is the top left and w,h is the width and height
    """
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    if (score is None):
        return np.array([x[0] - w / 2., x[1] - h / 2., w, h]).reshape((1, 4))
    else:
        return np.array([x[0] - w / 2., x[1] - h / 2., w, h, score]).reshape((1, 5))


class KalmanBoxTracker(object):
    """
    This class represents the internal state of individual tracked objects observed as bbox.
    """
    count = 0

    def __init__(self, bbox):
        """
        Initialises a tracker using initial bounding box.
        """
        # define constant velocity model
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([[1, 0, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0, 1], [
                             0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 1]])
        self.kf.H = np.array([[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0],  # type: ignore
                             [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]])

        self.kf.R[2:, 2:] *= 10.
        self.kf.P[4:, 4:] *= 1000.  # give high uncertainty to the unobservable initial velocities
        self.kf.P *= 10.
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = convert_bbox_to_z(bbox)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

        self.score = 0.0
        self.cls_name = ""

    def update(self, bbox):
        """
        Updates the state vector with observed bbox.
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))

    def predict(self):
        """
        Advances the state vector and returns the predicted bounding box estimate.
        """
        if ((self.kf.x[6] + self.kf.x[2]) <= 0):
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if (self.time_since_update > 0):
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(convert_x_to_bbox(self.kf.x))
        return self.history[-1]

    def get_state(self):
        """
        Returns the current bounding box estimate.
        """
        return convert_x_to_bbox(self.kf.x)


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    """
    Assigns detections to tracked object (both represented as bounding boxes)

    Returns 3 lists of matches, unmatched_detections and unmatched_trackers
    """
    if (len(trackers) == 0):
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)

    if (len(detections) == 0):
        return np.empty((0, 2), dtype=int), np.empty((0,), dtype=int), np.arange(len(trackers))

    iou_matrix = iou_batch(detections, trackers)

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = linear_assignment(-iou_matrix)
    else:
        matched_indices = np.empty(shape=(0, 2))

    unmatched_detections = []
    for d, det in enumerate(detections):
        if (d not in matched_indices[:, 0]):
            unmatched_detections.append(d)
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if (t not in matched_indices[:, 1]):
            unmatched_trackers.append(t)

    # filter out matched with low IOU
    matches = []
    for m in matched_indices:
        if (iou_matrix[m[0], m[1]] < iou_threshold):
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))
    if (len(matches) == 0):
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


class SimpleSortTracker(object):
    def __init__(self, max_age=1, n_init=3, iou_threshold=0.3):
        """
        Sets key parameters for SORT
        """
        self.max_age = max_age
        self.n_init = n_init
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, dets_dict):
        dets = [[det_roi["x"], det_roi["y"], det_roi["w"], det_roi["h"], det_roi["score"]]
                for det_roi in dets_dict]
        dets = np.array(dets)
        self.frame_count += 1
        # get predicted locations from existing trackers.
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        ret = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, trks, self.iou_threshold)

        # update matched trackers with assigned detections
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :])
            self.trackers[m[1]].clzs_name = dets_dict[m[0]]["cls_name"]
            self.trackers[m[1]].score = dets_dict[m[0]]["score"]

        # create and initialise new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i, :])
            trk.cls_name = dets_dict[i]["cls_name"]
            trk.score = dets_dict[i]["score"]
            self.trackers.append(trk)
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            if (trk.time_since_update < 1) and (trk.hit_streak
                                                >= self.n_init or self.frame_count <= self.n_init):
                # +1 as MOT benchmark requires positive
                ret.append({
                    "x": float(d[0]),
                    "y": float(d[1]),
                    "w": float(d[2]),
                    "h": float(d[3]),
                    "track_id": trk.id + 1,
                    "score": float(trk.score),
                    "cls_name": trk.cls_name,
                })
            i -= 1
            # remove dead tracklet
            if (trk.time_since_update > self.max_age):
                self.trackers.pop(i)
        return ret
