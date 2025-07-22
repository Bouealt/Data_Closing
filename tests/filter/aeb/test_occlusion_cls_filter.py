import unittest
import numpy as np
import sys
from data_closing.filters import OcclusionClsFilter

class OcclusionClsFilterTest(unittest.TestCase):

    def setUp(self):
        self.filter_key = "have_occlusion_cls"
        self.model_source = "occlusion_cls_extractor"
        self.op = OcclusionClsFilter(
            task_id="aeb",
            filter_key=self.filter_key,
            model_source=self.model_source
        )
        self.min_frames = self.op.min_frames
        self.occ_threshold = self.op.occ_threshold

    def _make_data_item(self, scene_cnn_results):
        return {"extractor_results": {self.model_source: scene_cnn_results}}

    def _assert_filter(self, scene_cnn_results, expected, op=None, msg=None):
        op = op or self.op
        data = self._make_data_item(scene_cnn_results)
        result = op.apply(data)
        actual = result["occlusion_cls_filter"][self.filter_key]
        self.assertEqual(actual, expected, msg)

    def test_above_threshold_trigger(self):
        """Frames > threshold, count ≥ min_frames -> trigger"""
        self._assert_filter([0.8] * (self.min_frames + 1), True)

    def test_below_threshold_no_trigger(self):
        """Frames < threshold, even count ≥ min_frames -> not trigger"""
        self._assert_filter([0.5] * (self.min_frames + 1), False)

    def test_exactly_min_frames(self):
        """Exactly min_frames abnormal"""
        self._assert_filter([0.8] * self.min_frames, True)

    def test_edge_threshold(self):
        """== threshold (should not count as abnormal)"""
        self._assert_filter([self.occ_threshold] * (self.min_frames + 5), False)

    def test_mixed_dict_and_float(self):
        """Mix float and dict input"""
        probs = [{"pred_scores": [0.1, 0.8]}]*10 + [0.8]*10
        self._assert_filter(probs, True)

    def test_invalid_types(self):
        """Various invalid types"""
        for case in [
            None, [], [None], ["str"], [12345], [{"pred_scores": [0.1, "inv"]}],
            [{"pred_scores": "inv"}], [{"invalid": [0.1, 0.9]}]
        ]:
            self._assert_filter(case, False)

    def test_dict_input(self):
        """Dict with pred_scores input"""
        self._assert_filter([{"pred_scores": [0.1, 0.8]}] * (self.min_frames + 2), True)

    def test_param_min_frames(self):
        """Custom min_frames"""
        op = OcclusionClsFilter(min_frames=1)
        self._assert_filter([0.8], True, op)
        op2 = OcclusionClsFilter(min_frames=100)
        self._assert_filter([0.8]*10, False, op2)

    def test_param_occ_threshold(self):
        """Custom occ_threshold"""
        op = OcclusionClsFilter(occ_threshold=0.5)
        self._assert_filter([0.6]*20, True, op)

    def test_invalid_numbers(self):
        """NaN/inf/-1/2.0都不算abnormal"""
        for value in [np.nan, np.inf, -1, 2.0]:
            self._assert_filter([value]*self.min_frames, False)

    def test_empty_list(self):
        self._assert_filter([], False)

    def test_no_results(self):
        data = {}
        result = self.op.apply(data)
        self.assertFalse(result["occlusion_cls_filter"][self.filter_key])

    def test_model_source_missing(self):
        data = {"extractor_results": {"other_model": [0.8]}}
        result = self.op.apply(data)
        self.assertFalse(result["occlusion_cls_filter"][self.filter_key])

    def test_mixed_valid_and_invalid(self):
        mix = [{"pred_scores": [0.1, 0.8]}]*self.min_frames + [None, "inv", {"pred_scores": [0.1, 0.5]}]
        self._assert_filter(mix, True)

if __name__ == '__main__':
    unittest.main()
