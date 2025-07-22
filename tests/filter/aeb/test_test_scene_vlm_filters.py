import unittest
from collections import defaultdict
import sys
from data_closing.filters import SceneVlmFilter

class SceneVlmFilterTest(unittest.TestCase):
    """Unit tests for SceneVlmFilter with true/false parsing"""

    @classmethod
    def setUpClass(cls):
        """Class-level initialization (runs once)"""
        cls.filter_key = "have_scene_vlm"
        cls.model_source = "qwen_vlm_extractor"
        cls.task_id = "aeb"
        # Default field value options
        cls.valid_values = {
            "video_location": ["city road", "highway", "urban road", "urban village road"],
            "video_period": ["dawn", "noon", "dusk", "night"],
            "video_weather": ["sunny", "cloudy", "rainy", "snowy", "foggy"],
            "video_illumination": ["dazzling", "low light", "street lighting", "normal light"],
            "have_tollbooth": [True, False],
            "have_tunnel": [True, False],
            "have_bus_station": [True, False],
            "have_construction_zone": [True, False],
            "have_overloaded_vehicle": [True, False],
            "have_construction_vehicle": [True, False],
            "have_video_anomaly": [True, False]
        }

    def setUp(self):
        """Initialize filter instance before each test"""
        self.op = SceneVlmFilter(
            task_id=self.task_id,
            filter_key=self.filter_key,
            model_source=self.model_source
        )

    def _make_data_item(self, raw_outputs):
        """Construct test data item with VLM outputs"""
        return {
            "extractor_results": {
                self.model_source: raw_outputs
            }
        }

    def _assert_all_fields(self, output, expected, msg=None):
        """Assert all fields in valid_values are expected."""
        for field in self.valid_values:
            self.assertEqual(output[field], expected, msg or f"Field {field} != {expected}")

    def test_full_scene_parsing(self):
        """Test complete scene parsing with valid true/false inputs"""
        raw_outputs = [
            ["true"],  # construction zone
            ["true, false, true"],  # toll_booth, tunnel, bus_stop
            ["false"],  # construction vehicle
            ["false"],  # overloaded tricycle
            ["Sunny\nlow light\nwet road\nhighway\nNight"],  # weather, lighting, road condition, road type, time
            ["false"]  # blurred video
        ]
        data = self._make_data_item(raw_outputs)
        result = self.op.apply(data)
        output = result["scene_vlm_filter"][self.filter_key]
        for field, valid_values in self.valid_values.items():
            self.assertIn(field, output)
            self.assertIn(output[field], valid_values, f"{field}={output[field]} not in {valid_values}")

    def test_empty_input(self):
        """Test behavior with empty input"""
        data = self._make_data_item([])
        result = self.op.apply(data)
        output = result["scene_vlm_filter"][self.filter_key]
        self._assert_all_fields(output, self.op.unknown_value)

    def test_partial_input(self):
        """Test handling of incomplete input"""
        raw_outputs = [
            ["invalid"],  # construction zone
            ["false, true"],  # incomplete: toll_booth, tunnel
            ["invalid"],  # construction vehicle
            ["invalid"],  # overloaded tricycle
            ["sunny, dazzling, dry road, city road, dawn"],  # weather, lighting, road, road type, time
            ["invalid"]  # blurred video
        ]
        data = self._make_data_item(raw_outputs)
        result = self.op.apply(data)
        output = result["scene_vlm_filter"][self.filter_key]

        # Valid fields
        self.assertEqual(output["video_weather"], "sunny")
        self.assertEqual(output["video_illumination"], "dazzling")
        self.assertEqual(output["video_location"], "city road")
        self.assertEqual(output["video_period"], "dawn")

        # Invalid fields
        for field in [
            "have_construction_zone", "have_construction_vehicle",
            "have_overloaded_vehicle", "have_video_anomaly"
        ]:
            self.assertEqual(output[field], self.op.unknown_value)

    def test_boolean_parsing_variants(self):
        """Test different boolean input variants (true/false)"""
        test_cases = [
            ("true", True), ("True", True), ("TRUE", True),
            ("false", False), ("False", False), ("FALSE", False),
            ("invalid", self.op.unknown_value)
        ]
        bool_fields = [
            "have_construction_zone", "have_tollbooth", "have_tunnel",
            "have_bus_station", "have_construction_vehicle",
            "have_overloaded_vehicle", "have_video_anomaly"
        ]
        for input_text, expected in test_cases:
            with self.subTest(input=input_text):
                raw_outputs = [
                    [input_text],  # construction zone
                    [f"{input_text}, {input_text}, {input_text}"],  # toll_booth, tunnel, bus_stop
                    [input_text],  # construction vehicle
                    [input_text],  # overloaded tricycle
                    ["cloudy\nstreet lighting\ndry road\ncountry\ndusk"],
                    [input_text]  # blurred video
                ]
                data = self._make_data_item(raw_outputs)
                result = self.op.apply(data)
                output = result["scene_vlm_filter"][self.filter_key]
                for field in bool_fields:
                    if expected == self.op.unknown_value:
                        self.assertEqual(output[field], expected, f"{field} parsing fail for {input_text}")
                    else:
                        self.assertIs(output[field], expected, f"{field} parsing fail for {input_text}")

    def test_category_matching(self):
        """Test category matching for each field with variant spellings"""
        # 字段和测试用例
        field_test_cases = {
            "video_weather": [
                ("sunny", "sunny"), ("sun", "unknown"), ("rainy", "rainy"),
                ("RAINY", "rainy"), ("SNOWY", "snowy"), ("FOGGY", "foggy")
            ],
            "video_illumination": [
                ("dazzling", "dazzling"), ("low light", "low light"),
                ("street light", "unknown"), ("normal light", "normal light"),
                ("glare", "unknown")
            ],
            "video_location": [
                ("city road", "city road"), ("CITY ROAD", "city road"),
                ("highway", "highway"), ("urban road", "urban road"),
                ("urban village road", "urban village road"),
                ("freeway road", "unknown")
            ],
            "video_period": [
                ("night", "night"), ("NIGHT", "night"),
                ("dawn", "dawn"), ("noon", "noon"), ("MIDDAY", "unknown")
            ]
        }
        base_parts = ["cloudy", "dazzling", "dry road", "city road", "dawn"]
        for field, cases in field_test_cases.items():
            for input_text, expected in cases:
                with self.subTest(field=field, input=input_text):
                    parts = base_parts.copy()
                    idx = {
                        "video_weather": 0, "video_illumination": 1,
                        "video_location": 3, "video_period": 4
                    }[field]
                    parts[idx] = input_text
                    raw_outputs = [
                        ["true"],
                        ["true, false, true"],
                        ["false"],
                        ["false"],
                        ["\n".join(parts)],
                        ["false"]
                    ]
                    data = self._make_data_item(raw_outputs)
                    result = self.op.apply(data)
                    output = result["scene_vlm_filter"][self.filter_key]
                    if expected == "unknown":
                        self.assertEqual(output[field], self.op.unknown_value)
                    else:
                        self.assertEqual(output[field], expected)

    def test_target_class_filtering(self):
        """Test filtering of target classes"""
        test_classes = ["video_weather", "have_construction_zone", "have_overloaded_vehicle"]
        limited_op = SceneVlmFilter(
            task_id=self.task_id,
            filter_key=self.filter_key,
            model_source=self.model_source,
            target_classes=test_classes
        )
        raw_outputs = [
            ["true"],
            ["true, false, true"],
            ["false"],
            ["false"],
            ["Sunny\nlow light\nwet road\nhighway\nnight"],
            ["false"]
        ]
        data = self._make_data_item(raw_outputs)
        result = limited_op.apply(data)
        output = result["scene_vlm_filter"][self.filter_key]
        self.assertEqual(set(output.keys()), set(test_classes))
        self.assertEqual(output["video_weather"], "sunny")
        self.assertEqual(output["have_construction_zone"], True)
        self.assertEqual(output["have_overloaded_vehicle"], False)

    def test_unknown_value_configuration(self):
        """Test custom unknown value configuration"""
        custom_unknown = "not_available"
        custom_op = SceneVlmFilter(
            task_id=self.task_id,
            filter_key=self.filter_key,
            model_source=self.model_source,
            unknown_value=custom_unknown
        )
        raw_outputs = [
            ["invalid"],
            ["invalid, invalid, invalid"],
            ["invalid"],
            ["invalid"],
            ["invalid\ninvalid\ninvalid\ninvalid\ninvalid"],
            ["invalid"]
        ]
        data = self._make_data_item(raw_outputs)
        result = custom_op.apply(data)
        output = result["scene_vlm_filter"][self.filter_key]
        self._assert_all_fields(output, custom_unknown)

    def test_malformed_input(self):
        """Test handling of malformed input"""
        malformed_inputs = [
            None, "", ["malformed list"], [["multiple", "elements"], ["more", "elements"]]
        ]
        for input_data in malformed_inputs:
            with self.subTest(input_type=type(input_data)):
                data = self._make_data_item(input_data)
                result = self.op.apply(data)
                output = result["scene_vlm_filter"][self.filter_key]
                self._assert_all_fields(output, self.op.unknown_value)

    def test_category_normalization(self):
        """Test case-insensitive and whitespace-insensitive matching for each field"""
        field_test_cases = {
            "video_weather": [
                ("  sunny  ", "sunny"), ("CLOUDY", "cloudy"), ("RAINY ", "rainy"),
                ("  snowy  ", "snowy"), ("FOGGY", "foggy"), ("sun", "unknown")
            ],
            "video_illumination": [
                ("dazzling", "dazzling"), ("LOW LIGHT", "low light"),
                ("STREET LIGHTING", "street lighting"),
                (" NORMAL LIGHT ", "normal light"), ("glare", "unknown")
            ],
            "video_location": [
                ("CITY ROAD", "city road"), ("highway", "highway"),
                ("URBAN VILLAGE ROAD", "urban village road"), ("country road", "unknown")
            ],
            "video_period": [
                ("DAWN", "dawn"), (" NOON ", "noon"),
                ("DUSK", "dusk"), ("MIDNIGHT", "unknown")
            ]
        }
        base_parts = ["cloudy", "dazzling", "dry road", "city road", "dawn"]
        for field, test_cases in field_test_cases.items():
            for input_text, expected in test_cases:
                with self.subTest(field=field, input=input_text):
                    parts = base_parts.copy()
                    idx = {
                        "video_weather": 0, "video_illumination": 1,
                        "video_location": 3, "video_period": 4
                    }[field]
                    parts[idx] = input_text
                    raw_outputs = [
                        ["true"],
                        ["true, false, true"],
                        ["false"],
                        ["false"],
                        ["\n".join(parts)],
                        ["false"]
                    ]
                    data = self._make_data_item(raw_outputs)
                    result = self.op.apply(data)
                    output = result["scene_vlm_filter"][self.filter_key]
                    if expected == "unknown":
                        self.assertEqual(output[field], self.op.unknown_value)
                    else:
                        self.assertEqual(output[field], expected)

    def test_multi_word_category_matching(self):
        """Test multi-word category matching"""
        test_cases = [
            ("city road", "city road"),
            ("highway", "highway"),
            ("urban village road", "urban village road"),
            ("main street", "unknown")
        ]
        for input_text, expected in test_cases:
            with self.subTest(input=input_text):
                raw_outputs = [
                    ["true"],
                    ["true, false, true"],
                    ["true"],
                    ["false"],
                    [f"{input_text}, dazzling, dry road, {input_text}, dawn"],
                    ["false"]
                ]
                data = self._make_data_item(raw_outputs)
                result = self.op.apply(data)
                output = result["scene_vlm_filter"][self.filter_key]
                if expected == "unknown":
                    self.assertEqual(output["video_location"], self.op.unknown_value)
                else:
                    self.assertEqual(output["video_location"], expected)

    def test_robustness_to_missing_fields(self):
        """Test robustness to missing fields in extractor results"""
        data = {
            "extractor_results": {
                "other_model": "test_data"
            }
        }
        result = self.op.apply(data)
        output = result["scene_vlm_filter"][self.filter_key]
        self._assert_all_fields(output, self.op.unknown_value)

if __name__ == '__main__':
    unittest.main()
