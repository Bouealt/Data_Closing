import unittest
import sys
from data_closing.filters import ComingVehicleTurnFilter

class ComingVehicleTurnFilterTest(unittest.TestCase):

    def setUp(self):
        self.filter_key = "coming_vehicle_turn"
        self.model_source = "det_header_parser"
        self.task_id = "aeb"
        self.video_width = 1280
        self.op = ComingVehicleTurnFilter(
            task_id=self.task_id,
            filter_key=self.filter_key,
            model_source=self.model_source,
            iou_threshold=0.5
        )

    def _make_detection(self, x, y, w, h, cls_name):
        return {"x": x, "y": y, "w": w, "h": h, "cls_name": cls_name, "score": 0.7}

    def _make_frame(self, detections):
        return {"det_roi": detections}

    def _make_aeb_frame(self, frame_pts, steering_angle):
        return {
            "frame_pts": frame_pts,
            "aeb_can_information": {"steering_wheel_angle": steering_angle}
        }

    def _make_data_item(self, det_headers, aeb_headers=None):
        return {
            "parsed_headers": {
                "aeb_header_parser": aeb_headers or [],
                self.model_source: det_headers
            },
            "metainfo": {
                "raw_ai_info": {"ai_info": {"width": self.video_width}}
            }
        }

    def _assert_filter(self, result, expected, msg=None):
        actual = result["coming_vehicle_turn_filter"][self.filter_key]
        self.assertEqual(actual, expected, msg)

    def test_left_turn_with_tracking(self):
        """Simulate left turn with tracking, should trigger filter"""
        x_values = list(range(400, 1171, 30))
        det_headers = [
            self._make_frame([self._make_detection(x, 200, 100, 200, "car_front")])
            for x in x_values
        ]
        aeb_headers = [self._make_aeb_frame(i, 5) for i in range(len(det_headers))]
        data = self._make_data_item(det_headers, aeb_headers)
        result = self.op.apply(data)
        self._assert_filter(result, True)

    def test_straight_without_turn(self):
        """Straight trajectory, should NOT trigger filter"""
        x_values = [600, 620, 640, 660, 680]
        det_headers = [
            self._make_frame([self._make_detection(x, 200, 100, 200, "car_front")])
            for x in x_values
        ]
        aeb_headers = [self._make_aeb_frame(i, 5) for i in range(len(det_headers))]
        data = self._make_data_item(det_headers, aeb_headers)
        result = self.op.apply(data)
        self._assert_filter(result, False)

    def test_high_steering_angle(self):
        """Steering angle too high, should NOT trigger filter"""
        x_values = list(range(500, 1150, 20))
        det_headers = [
            self._make_frame([self._make_detection(x, 200, 100, 200, "car_front")])
            for x in x_values
        ]
        aeb_headers = [self._make_aeb_frame(i, 15) for i in range(len(det_headers))]
        data = self._make_data_item(det_headers, aeb_headers)
        result = self.op.apply(data)
        self._assert_filter(result, False)

    def test_no_detection(self):
        """No detections, should NOT trigger filter"""
        det_headers = [self._make_frame([]), self._make_frame([])]
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_filter(result, False)

    def test_multiple_tracks(self):
        """Multiple tracked objects, one meets left turn, should trigger filter"""
        det_headers = []
        left_car_x = list(range(500, 1160, 25))
        other_car_x = [800, 800, 810, 810, 820, 820, 840, 820, 860, 860, 880, 880, 900, 900, 920, 920, 940, 940, 940, 940, 940, 940, 940, 940, 960, 960, 960]
        for i in range(len(left_car_x)):
            dets = [
                self._make_detection(left_car_x[i], 200, 100, 200, "car_front"),
                self._make_detection(other_car_x[min(i, len(other_car_x)-1)], 200, 100, 200, "car_front")
            ]
            det_headers.append(self._make_frame(dets))
        aeb_headers = [self._make_aeb_frame(i, 5) for i in range(len(det_headers))]
        data = self._make_data_item(det_headers, aeb_headers)
        result = self.op.apply(data)
        self._assert_filter(result, True)

if __name__ == '__main__':
    unittest.main()
