import unittest
import numpy as np
import sys
from data_closing.filters import ZebraCrossingFilter

class ZebraCrossingFilterTest(unittest.TestCase):
    def setUp(self):
        """Prepare common variables and default test settings."""
        self.filter_key = "zebra_crossing"
        self.model_source = "det_header_parser"
        self.task_id = "aeb"
        self.default_bbox = (400, 300, 400, 100)
        self.low_conf_bbox = (400, 300, 400, 100)
        self.op = ZebraCrossingFilter(
            task_id=self.task_id,
            filter_key=self.filter_key,
            model_source=self.model_source
        )

    def _make_detection(self, x, y, w, h, cls_name="zebra_crossing", score=0.8):
        """Construct a detection box."""
        return {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "cls_name": cls_name,
            "score": score
        }

    def _make_frame(self, detections):
        """Construct a frame with given detections."""
        return {"det_roi": detections}

    def _make_data_item(self, det_headers):
        """Construct the whole data item."""
        return {
            "parsed_headers": {
                self.model_source: det_headers
            },
            "metainfo": {
                "raw_ai_info": {
                    "ai_info": {
                        "width": 1280
                    }
                }
            }
        }

    def assertFilter(self, result, expected, msg=None):
        """Assert filter result for zebra_crossing_filter."""
        actual = result["zebra_crossing_filter"][self.filter_key]
        if msg is None:
            msg = f"Expected filter {expected}, but got {actual}. Result: {result}"
        self.assertEqual(actual, expected, msg)

    def test_zebra_crossing_present_and_not_present(self):
        """
        Test both zebra crossing present for enough frames (should filter)
        and less than threshold frames (should NOT filter).
        """
        for frame_count, expected in [(30, True), (20, False)]:
            with self.subTest(frame_count=frame_count):
                det_headers = [
                    self._make_frame([
                        self._make_detection(*self.default_bbox)
                    ]) for _ in range(frame_count)
                ]
                data = self._make_data_item(det_headers)
                result = self.op.apply(data)
                self.assertFilter(result, expected)

    def test_zebra_crossing_discontinuous(self):
        """
        Test with discontinuous detections, should NOT filter.
        """
        det_headers = []
        for i in range(30):
            if i % 4 == 0:
                det_headers.append(self._make_frame([
                    self._make_detection(*self.default_bbox)
                ]))
            else:
                det_headers.append(self._make_frame([]))

        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self.assertFilter(result, False)

    def test_multiple_tracks(self):
        """
        Test multiple tracks, one meets filter condition, should filter.
        """
        x1, y1, w1, h1 = self.default_bbox  # 25 frames
        x2, y2, w2, h2 = 200, 200, 300, 150  # 10 frames only

        det_headers = []
        for i in range(30):
            d1 = self._make_detection(x1, y1, w1, h1) if i < 25 else None
            d2 = self._make_detection(x2, y2, w2, h2) if i < 10 else None
            current_dets = [d for d in [d1, d2] if d is not None]
            det_headers.append(self._make_frame(current_dets))

        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self.assertFilter(result, True)

    def test_no_detection(self):
        """
        Test with all frames empty, should NOT filter.
        """
        det_headers = [self._make_frame([]) for _ in range(3)]
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self.assertFilter(result, False)

    def test_low_confidence_detection(self):
        """
        Test with all detections below confidence threshold, should NOT filter.
        """
        det_headers = [
            self._make_frame([
                self._make_detection(*self.low_conf_bbox, score=0.2)
            ]) for _ in range(25)
        ]
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self.assertFilter(result, False)

    def test_multiple_zebra_crossings(self):
        """
        Test two zebra crossings in parallel, only one needs to meet condition.
        """
        x1, y1, w1, h1 = self.default_bbox   # 25+ frames
        x2, y2, w2, h2 = 200, 200, 300, 150 # 10 frames

        det_headers = []
        for i in range(30):
            d1 = self._make_detection(x1, y1, w1, h1)
            d2 = self._make_detection(x2, y2, w2, h2) if i < 10 else None
            current_dets = [d1] if d2 is None else [d1, d2]
            det_headers.append(self._make_frame(current_dets))

        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self.assertFilter(result, True)

    def test_edge_position(self):
        """
        Test with a zebra crossing at the edge of the image, should filter.
        """
        x, y, w, h = 100, 100, 400, 100  # Near left edge
        det_headers = [
            self._make_frame([
                self._make_detection(x, y, w, h)
            ]) for _ in range(25)
        ]
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self.assertFilter(result, True)

if __name__ == '__main__':
    unittest.main()
