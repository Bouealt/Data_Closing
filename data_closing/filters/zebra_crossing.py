from collections import defaultdict
from typing import Any, List, Dict, Optional
import numpy as np
from ..registry import FILTER
from .abc_filter import ABCFilter
from ..core import utils
from .object_tracker import SimpleSortTracker


@FILTER.register_module()
class ZebraCrossingFilter:
    def __init__(self, bbox_threshold=0.3,
                 class_name: str = "zebra_crossing",
                 max_age: int = 10,
                 iou_threshold: float = 0.3,
                 n_init: int = 3,
                 required_frames: int = 25,
                 *args, **kwargs):
        self.bbox_threshold = bbox_threshold
        self.class_name = class_name
        self.required_frames = required_frames
        self.tracker = SimpleSortTracker(max_age=max_age,
                                         n_init=n_init,
                                         iou_threshold=iou_threshold)

    def apply(self, data):
        have_zebra_crossing = False
        track_id_count = defaultdict(int)
        parsed_headers = data["parsed_headers"]                                      #board results
        det_headers = parsed_headers.get("det_header_parser", None)
        # det_headers = data["extractor_results"]["det_gdino_extractor"]                 #large model results
        if det_headers is not None:
            zebra_tracks = self._construct_zebra_tracks(det_headers)

            for track_id, tracks in zebra_tracks.items():
                for track in tracks:
                    track_id = track['track_id']
                    track_id_count[track_id] += 1
                if track_id_count[track_id] >= self.required_frames:
                    have_zebra_crossing = True

        return {
            utils.camel_to_snake(
                self.__class__.__name__): {
                "zebra_crossing_scene": have_zebra_crossing}}

    def _construct_zebra_tracks(self, det_headers):
        zebra_tracks = defaultdict(list)
        for header in det_headers:
            current_detections = []
            for det_roi in header["det_roi"]:
                if (det_roi["cls_name"] == self.class_name and       #########board   cls_name   gdino   clz_name
                        det_roi["score"] >= self.bbox_threshold):
                    current_detections.append(det_roi)

            current_tracks = self.tracker.update(current_detections)
            for track in current_tracks:
                if track.get("track_id") is not None:
                    zebra_tracks[track["track_id"]].append(track)

        return zebra_tracks
