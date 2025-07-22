import unittest
import numpy as np
import sys
from data_closing.filters import SceneClsFilter

class SceneClsFilterTest(unittest.TestCase):
    """Unit tests for SceneClsFilter"""

    @classmethod
    def setUpClass(cls):
        # Static config shared for all tests
        cls.filter_key = "have_scene_cls"
        cls.model_source = "scene_cls_extractor"
        cls.task_id = "aeb"

    def setUp(self):
        # Fresh filter for every test
        self.op = SceneClsFilter(
            task_id=self.task_id,
            filter_key=self.filter_key,
            model_source=self.model_source
        )
        self.valid_fields = {
            "video_location": self.op.STREET_NAMES + (self.op.unknown_value,),
            "video_period": ("day", "night", self.op.unknown_value),
            "have_foggy": (True, False, self.op.unknown_value),
            "have_rainy": (True, False, self.op.unknown_value),
            "have_strong_light": (True, False, self.op.unknown_value),
            "have_wet_road": (True, False, self.op.unknown_value),
            "have_snowy": (True, False, self.op.unknown_value),
            "have_ramp": (True, False, self.op.unknown_value),
            "have_tunnel": (True, False, self.op.unknown_value),
            "have_right_turn": (True, False, self.op.unknown_value),
            "have_bus_station": (True, False, self.op.unknown_value)
        }

    def _make_data_item(self, extractor_results):
        """Construct test data item with scene classification results"""
        return {
            "extractor_results": {
                self.model_source: extractor_results
            }
        }

    def _generate_street_probs(self, street_idx, count, score=None):
        """Generate softmax-like street probabilities"""
        scores = [0.05] * len(self.op.STREET_NAMES)
        scores[street_idx] = 0.8 if score is None else score
        return [scores.copy() for _ in range(count)]

    def _generate_scene_probs(self, scene_indices, count, score=None):
        """Generate sigmoid-like scene probabilities"""
        scores = [0.5] * 10  # 10 scene classes
        for idx in scene_indices:
            scores[idx] = 0.8 if score is None else score
        return [scores.copy() for _ in range(count)]

    def _assert_all_fields_unknown(self, output):
        for field in self.valid_fields:
            self.assertEqual(output[field], self.op.unknown_value, f"Field {field} is not unknown.")

    def _assert_all_fields_in_enum(self, output):
        for field, valid_values in self.valid_fields.items():
            self.assertIn(output[field], valid_values, f"Field {field}={output[field]} not in {valid_values}")

    def test_full_scene_parsing(self):
        """Test parsing with valid inputs"""
        street_probs = self._generate_street_probs(0, 30)
        scene_probs = self._generate_scene_probs([0, 1, 2, 3, 4], 30)
        street_probs += self._generate_street_probs(1, 10)
        scene_probs += self._generate_scene_probs([0, 1], 10)
        extractor_results = [
            {"pred_scores": [s, st]}
            for s, st in zip(scene_probs, street_probs)
        ]
        data = self._make_data_item(extractor_results)
        result = self.op.apply(data)
        output = result["scene_cls_filter"][self.filter_key]
        for field in self.valid_fields:
            self.assertIn(field, output)
        self.assertEqual(output["video_location"], "city")
        self.assertEqual(output["video_period"], "night")
        self.assertTrue(output["have_foggy"])
        self.assertTrue(output["have_rainy"])
        self.assertTrue(output["have_strong_light"])
        self.assertTrue(output["have_wet_road"])

    def test_empty_input(self):
        """Test empty input"""
        data = self._make_data_item([])
        result = self.op.apply(data)
        output = result["scene_cls_filter"][self.filter_key]
        self._assert_all_fields_unknown(output)

    def test_invalid_model_source(self):
        """Test with wrong model_source"""
        data = {"extractor_results": {"other_model": "test_data"}}
        result = self.op.apply(data)
        output = result["scene_cls_filter"][self.filter_key]
        self._assert_all_fields_unknown(output)

    def test_video_location_majority(self):
        """Test video_location for each majority class"""
        for street_idx, street_name in enumerate(self.op.STREET_NAMES):
            street_probs = self._generate_street_probs(street_idx, 25)
            scene_probs = self._generate_scene_probs([], 25)
            # Add minority frames
            for _ in range(len(self.op.STREET_NAMES) - 1):
                street_probs += self._generate_street_probs((street_idx + 1) % len(self.op.STREET_NAMES), 5)
                scene_probs += self._generate_scene_probs([], 5)
            extractor_results = [
                {"pred_scores": [s, st]}
                for s, st in zip(scene_probs, street_probs)
            ]
            data = self._make_data_item(extractor_results)
            result = self.op.apply(data)
            output = result["scene_cls_filter"][self.filter_key]
            with self.subTest(street=street_name):
                self.assertEqual(output["video_location"], street_name)

    def test_video_location_undetermined(self):
        """Test no majority video_location"""
        street_probs, scene_probs = [], []
        for i in range(len(self.op.STREET_NAMES)):
            street_probs += self._generate_street_probs(i, 10)
            scene_probs += self._generate_scene_probs([], 10)
        extractor_results = [
            {"pred_scores": [s, st]}
            for s, st in zip(scene_probs, street_probs)
        ]
        data = self._make_data_item(extractor_results)
        result = self.op.apply(data)
        output = result["scene_cls_filter"][self.filter_key]
        self.assertEqual(output["video_location"], self.op.unknown_value)

    def test_video_period_majority(self):
        """Test video_period majority"""
        scene_probs = self._generate_scene_probs([0], 25)  # night
        street_probs = self._generate_street_probs(0, 25)
        extractor_results = [
            {"pred_scores": [s, st]} for s, st in zip(scene_probs, street_probs)
        ]
        data = self._make_data_item(extractor_results)
        result = self.op.apply(data)
        output = result["scene_cls_filter"][self.filter_key]
        self.assertEqual(output["video_period"], "night")

        scene_probs = self._generate_scene_probs([], 25)  # day
        street_probs = self._generate_street_probs(0, 25)
        extractor_results = [
            {"pred_scores": [s, st]} for s, st in zip(scene_probs, street_probs)
        ]
        data = self._make_data_item(extractor_results)
        result = self.op.apply(data)
        output = result["scene_cls_filter"][self.filter_key]
        self.assertEqual(output["video_period"], "day")

    def test_invalid_input_formats(self):
        """Test various invalid input formats"""
        for input_data in [None, [], [None], [{"pred_scores": "invalid"}], [{"pred_scores": [0.5, 0.5]}, {"pred_scores": "invalid"}]]:
            with self.subTest(input_type=type(input_data)):
                data = self._make_data_item(input_data)
                result = self.op.apply(data)
                output = result["scene_cls_filter"][self.filter_key]
                self._assert_all_fields_unknown(output)

    def test_no_extractor_results(self):
        """Test with missing extractor_results"""
        data = {}
        result = self.op.apply(data)
        output = result["scene_cls_filter"][self.filter_key]
        self._assert_all_fields_unknown(output)

    def test_missing_pred_scores(self):
        """Test missing pred_scores in some frames"""
        scene_probs = self._generate_scene_probs([1, 7], 20)
        street_probs = self._generate_street_probs(0, 20)
        extractor_results = [
            {"pred_scores": [s, st]} if i < 15 else {"invalid_scores": [s, st]}
            for i, (s, st) in enumerate(zip(scene_probs, street_probs))
        ]
        data = self._make_data_item(extractor_results)
        result = self.op.apply(data)
        output = result["scene_cls_filter"][self.filter_key]
        self.assertEqual(output["video_location"], "city")
        self.assertEqual(output["video_period"], "night")
        self.assertTrue(output["have_foggy"])
        self.assertTrue(output["have_tunnel"])

    def test_all_fields_in_enum(self):
        """Test all fields are valid enum or unknown"""
        scene_probs = self._generate_scene_probs(list(range(10)), 20)
        street_probs = self._generate_street_probs(0, 20)
        extractor_results = [
            {"pred_scores": [s, st]} for s, st in zip(scene_probs, street_probs)
        ]
        data = self._make_data_item(extractor_results)
        result = self.op.apply(data)
        output = result["scene_cls_filter"][self.filter_key]
        self._assert_all_fields_in_enum(output)

    def test_custom_unknown_value(self):
        """Test custom unknown value"""
        op = SceneClsFilter(unknown_value="N/A")
        data = self._make_data_item([])
        result = op.apply(data)
        output = result["scene_cls_filter"][op.filter_key]
        for field in op.target_classes:
            self.assertEqual(output[field], "N/A")

    def test_target_class_filtering(self):
        """Test filtering by target_classes"""
        test_classes = ["video_location", "video_period", "have_foggy", "have_tunnel"]
        limited_op = SceneClsFilter(target_classes=test_classes)
        scene_probs = self._generate_scene_probs([1, 7], 25)
        street_probs = self._generate_street_probs(0, 25)
        extractor_results = [
            {"pred_scores": [s, st]} for s, st in zip(scene_probs, street_probs)
        ]
        data = self._make_data_item(extractor_results)
        result = limited_op.apply(data)
        output = result["scene_cls_filter"][limited_op.filter_key]
        self.assertEqual(set(output.keys()), set(test_classes))
        self.assertEqual(output["video_location"], "city")
        self.assertEqual(output["video_period"], "night")
        self.assertTrue(output["have_foggy"])
        self.assertTrue(output["have_tunnel"])

if __name__ == '__main__':
    unittest.main()
