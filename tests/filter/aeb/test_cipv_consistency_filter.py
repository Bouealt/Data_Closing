import unittest
import sys
from data_closing.filters import CipvConsistencyFilter

class CipvConsistencyFilterTest(unittest.TestCase):

    def setUp(self):
        """Setup common test data and filter."""
        self.filter_key = "cipv_consistency"
        self.iou_threshold = 0.5
        self.min_frames = 5
        self.model_source = "gdino_det_extractor"
        self.op = CipvConsistencyFilter(
            task_id="aeb",
            filter_key=self.filter_key,
            model_source=self.model_source,
            iou_threshold=self.iou_threshold,
            min_frames=self.min_frames
        )
        # Standard test bboxes/classes
        self.plate_boxes = [[10,10,100,100]]
        self.plate_classes = ["car"]
        self.lm_boxes_good = [[10,10,100,100]]
        self.lm_classes_good = ["car"]
        self.lm_boxes_bad = [[100,100,200,200]]
        self.lm_classes_bad = ["car"]
        self.lm_classes_other = ["bus"]

    def _make_frame(self, boxes, classes):
        """Construct frame with boxes and classes."""
        return {
            "det_roi": [
                {"cls_name": cls, "x": box[0], "y": box[1], "w": box[2]-box[0], "h": box[3]-box[1], "is_cipv": "true"}
                for box, cls in zip(boxes, classes)
            ]
        }

    def _make_data_item(self, plate_headers, lm_headers):
        """Compose data item."""
        return {
            "parsed_headers": {"det_header_parser": plate_headers},
            "extractor_results": {self.model_source: lm_headers}
        }

    def _assert_filter(self, result, expected, msg=None):
        actual = result["cipv_consistency_filter"][self.filter_key]
        self.assertEqual(actual, expected, msg or f"Filter result: {actual}, expected: {expected}")

    def test_consistent_frames(self):
        """All frames consistent, should not trigger filter."""
        plate_headers = [self._make_frame(self.plate_boxes, self.plate_classes) for _ in range(10)]
        lm_headers = [self._make_frame(self.lm_boxes_good, self.lm_classes_good) for _ in range(10)]
        data = self._make_data_item(plate_headers, lm_headers)
        result = self.op.apply(data)
        self._assert_filter(result, False)

    def test_consecutive_inconsistent_frames_trigger(self):
        """Consecutive inconsistent frames over threshold, should trigger."""
        plate_headers = [self._make_frame(self.plate_boxes, self.plate_classes)] * 6
        lm_headers = [self._make_frame(self.lm_boxes_bad, self.lm_classes_bad)] * 6
        data = self._make_data_item(plate_headers, lm_headers)
        result = self.op.apply(data)
        self._assert_filter(result, True)

    def test_non_consecutive_inconsistent_frames_no_trigger(self):
        """Non-consecutive inconsistent frames should not trigger."""
        plate_headers, lm_headers = [], []
        for i in range(10):
            plate_headers.append(self._make_frame(self.plate_boxes, self.plate_classes))
            if i % 2 == 0:
                lm_headers.append(self._make_frame(self.lm_boxes_bad, self.lm_classes_bad))
            else:
                lm_headers.append(self._make_frame(self.lm_boxes_good, self.lm_classes_good))
        data = self._make_data_item(plate_headers, lm_headers)
        result = self.op.apply(data)
        self._assert_filter(result, False)

    def test_class_mismatch_triggers(self):
        """Class mismatch with high IoU, should trigger filter."""
        plate_headers = [self._make_frame(self.plate_boxes, self.plate_classes)] * 6
        lm_headers = [self._make_frame(self.lm_boxes_good, self.lm_classes_other)] * 6
        data = self._make_data_item(plate_headers, lm_headers)
        result = self.op.apply(data)
        self._assert_filter(result, True)

    def test_iou_below_threshold_triggers(self):
        """IoU below threshold should trigger filter."""
        plate_headers = [self._make_frame(self.plate_boxes, self.plate_classes)] * 10
        lm_headers = [self._make_frame(self.lm_boxes_bad, self.lm_classes_good)] * 10
        data = self._make_data_item(plate_headers, lm_headers)
        result = self.op.apply(data)
        self._assert_filter(result, True)

    def test_no_lm_detections_no_trigger(self):
        """No large model detections, should NOT trigger."""
        plate_headers = [self._make_frame(self.plate_boxes, self.plate_classes)] * 6
        lm_headers = [{"det_roi": []}] * 6
        data = self._make_data_item(plate_headers, lm_headers)
        result = self.op.apply(data)
        self._assert_filter(result, False)

    def test_no_plate_detections_no_trigger(self):
        """No plate detections, should NOT trigger."""
        plate_headers = [{"det_roi": []}] * 6
        lm_headers = [self._make_frame(self.lm_boxes_good, self.lm_classes_good)] * 6
        data = self._make_data_item(plate_headers, lm_headers)
        result = self.op.apply(data)
        self._assert_filter(result, False)

    def test_bbox_adjustment_for_bottom_third(self):
        """Test bbox adjustment bottom third effect."""
        op = CipvConsistencyFilter(
            adjust_bbox_bottom_third=True,
            target_classes=["car_reg"],
            model_source=self.model_source
        )
        header = {
            "det_roi": [{
                "cls_name": "car_reg",
                "x": 100, "y": 100, "w": 50, "h": 150
            }]
        }
        boxes, classes = op._extract_lm_detections(header)
        expected_box = [100, 200, 150, 250]  # [x1, y1+2/3h, x2, y2]
        self.assertEqual(boxes, [expected_box], "Adjusted bbox not as expected.")

if __name__ == '__main__':
    unittest.main()
