import unittest
import sys
from data_closing.filters import PedestrianDensityFilter

class PedestrianDensityFilterTest(unittest.TestCase):
    """Unit tests for PedestrianDensityFilter"""

    def setUp(self):
        self.filter_key = "have_pedestrian_density"
        self.model_source = "det_header_parser"
        self.task_id = "aeb"
        self.op = PedestrianDensityFilter(
            task_id=self.task_id,
            filter_key=self.filter_key,
            model_source=self.model_source
        )
        self.num_person = self.op.num_person
        self.min_frames = self.op.min_frames

    def _make_detection(self, cls_name):
        return {"cls_name": cls_name, "distance": 10.0}

    def _make_frame(self, detections):
        return {"det_roi": detections}

    def _make_data_item(self, det_headers):
        return {
            "parsed_headers": {self.model_source: det_headers},
            "metainfo": {
                "raw_ai_info": {"ai_info": {"width": 1280}}
            }
        }

    def _assert_density(self, output, expected, msg=None):
        self.assertEqual(output["pedestrian_density_filter"][self.filter_key], expected, msg)

    def test_dense_should_trigger(self):
        det_headers = [
            self._make_frame([self._make_detection("person")] * (self.num_person + 5))
            for _ in range(self.min_frames)
        ]
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_density(result, True)

    def test_sparse_should_not_trigger(self):
        det_headers = [
            self._make_frame([self._make_detection("person")] * (self.num_person - 5))
            for _ in range(self.min_frames)
        ]
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_density(result, False)

    def test_mixed_classes_should_trigger(self):
        det_headers = []
        for _ in range(self.min_frames + 2):
            targets = [self._make_detection("person")] * (self.num_person + 2)
            others = [self._make_detection("car")] * 5
            det_headers.append(self._make_frame(targets + others))
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_density(result, True)

    def test_not_enough_consecutive_frames(self):
        det_headers = []
        for i in range(10):
            if i % 2 == 0:
                detections = [self._make_detection("person")] * (self.num_person + 5)
            else:
                detections = [self._make_detection("person")] * (self.num_person - 5)
            det_headers.append(self._make_frame(detections))
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_density(result, False)

    def test_exact_min_frames_should_trigger(self):
        det_headers = [
            self._make_frame([self._make_detection("person")] * self.num_person)
            for _ in range(self.min_frames)
        ]
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_density(result, True)

    def test_one_dense_frame_min_frames_1(self):
        op = PedestrianDensityFilter(min_frames=1)
        det_headers = [
            self._make_frame([self._make_detection("person")] * (self.num_person + 5))
        ]
        data = self._make_data_item(det_headers)
        result = op.apply(data)
        self._assert_density(result, True)

    def test_no_detection_should_not_trigger(self):
        data = self._make_data_item([])
        result = self.op.apply(data)
        self._assert_density(result, False)

    def test_empty_frames_should_not_trigger(self):
        det_headers = [self._make_frame([]) for _ in range(10)]
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_density(result, False)

    def test_multiple_vru_types_should_trigger(self):
        vru_types = ["person", "bicyclist", "motorcyclist", "tricyclist"]
        det_headers = [
            self._make_frame([self._make_detection(vru_types[i % len(vru_types)]) for _ in range(self.num_person + 5)])
            for i in range(self.min_frames)
        ]
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_density(result, True)

    def test_non_target_classes_ignored(self):
        det_headers = []
        for _ in range(self.min_frames):
            targets = [self._make_detection("person")] * (self.num_person - 5)
            non_targets = [self._make_detection("car")] * 10
            det_headers.append(self._make_frame(targets + non_targets))
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_density(result, False)

    def test_partial_dense_frames_should_not_trigger(self):
        det_headers = []
        for i in range(self.min_frames + 2):
            if i < self.min_frames - 1:
                detections = [self._make_detection("person")] * (self.num_person + 5)
            else:
                detections = [self._make_detection("person")] * (self.num_person - 5)
            det_headers.append(self._make_frame(detections))
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_density(result, False)

    def test_invalid_model_source_should_not_trigger(self):
        data = {
            "parsed_headers": {"other_model": "test_data"}
        }
        result = self.op.apply(data)
        self._assert_density(result, False)

    def test_custom_thresholds_should_trigger(self):
        op = PedestrianDensityFilter(num_person=10, min_frames=3)
        det_headers = [
            self._make_frame([self._make_detection("person")] * 12)
            for _ in range(3)
        ]
        data = self._make_data_item(det_headers)
        result = op.apply(data)
        self._assert_density(result, True)

    def test_variable_vru_count_should_trigger(self):
        det_headers = []
        for i in range(self.min_frames + 2):
            if i < self.min_frames:
                detections = [self._make_detection("person")] * (self.num_person + 5)
            else:
                detections = [self._make_detection("person")] * (self.num_person - 5)
            det_headers.append(self._make_frame(detections))
        data = self._make_data_item(det_headers)
        result = self.op.apply(data)
        self._assert_density(result, True)

if __name__ == '__main__':
    unittest.main()
