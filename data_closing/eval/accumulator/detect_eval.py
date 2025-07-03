import numpy as np
from typing import Any, Dict, List
from collections import defaultdict
from .abc_accumulator import ABCAccumulator
from ...registry import ACCUMULATOR


@ACCUMULATOR.register_module()
class DetectionEval(ABCAccumulator):

    def __init__(self, from_key: str, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.from_key = from_key

    def apply(self, data: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        REQUEST_KEY = 'precision_recall_generator'
        # 类似 {"car": [0.1, 0.2, ...]}
        scores = defaultdict(list)
        # 类似 {"car@iou@0.5": [1, 0, ...]}
        metrics = defaultdict(list)
        gt_sizes = defaultdict(lambda : 0)

        cipv_flags = defaultdict(list)
        for video_data in data:
            if REQUEST_KEY in video_data and self.from_key in video_data[REQUEST_KEY]:
                data = video_data[REQUEST_KEY][self.from_key]
                for frame in data:
                    for clz_tp_fp in frame:
                        cls_name = clz_tp_fp["cls_name"]  # type: ignore
                        cls_score = clz_tp_fp["score"]  # type: ignore
                        cls_metric = clz_tp_fp["metric"]  # type: ignore
                        cls_gt_size: int = clz_tp_fp["gt_num"]  # type: ignore

                        if "is_cipv" in clz_tp_fp:
                            cipv_flags[cls_name].extend(clz_tp_fp["is_cipv"])  # type: ignore
                        scores[cls_name].extend(cls_score)
                        gt_sizes[cls_name] += cls_gt_size
                        for metric in cls_metric:
                            for metric_name in metric:
                                metrics[metric_name].extend(metric[metric_name])  # type: ignore
        results = {}
        for metric_name in metrics:
            tp = metrics[metric_name]
            cipv_metric_name = f"{metric_name}$CIPV"
            name, iou_name, iou_threshold = metric_name.split("@")
            gt_size = gt_sizes[name]
            score = scores[name]
            assert len(tp) == len(score)

            tp = np.array(tp)
            score = np.array(score)
            sort_idx = np.argsort(-score)

            tp = tp[sort_idx]
            score = score[sort_idx]

            fp = 1 - tp

            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)

            if gt_size > 0 and len(tp_cumsum) == 0 and len(fp_cumsum) == 0:
                results[metric_name] = 0.
                if name in cipv_flags:
                    results[cipv_metric_name] = 0.
            else:
                precision = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, np.finfo(np.float64).eps)
                recall = tp_cumsum / gt_size
                ap = self._compute_ap(precision, recall)
                results[metric_name] = ap
                if name in cipv_flags:
                    cls_cipv_flags = cipv_flags[name]
                    cls_cipv_flags = np.array(cls_cipv_flags)
                    cipv_tp = tp[cls_cipv_flags]
                    cipv_fp = fp[cls_cipv_flags]

                    cipv_tp_cumsum = np.cumsum(cipv_tp)
                    cipv_fp_cumsum = np.cumsum(cipv_fp)

                    cipv_precision = cipv_tp_cumsum / \
                        np.maximum(cipv_tp_cumsum + cipv_fp_cumsum, np.finfo(np.float64).eps)
                    cipv_recall = cipv_tp_cumsum / len(cipv_tp_cumsum)

                    cipv_ap = self._compute_ap(cipv_precision, cipv_recall)
                    results[cipv_metric_name] = cipv_ap

        return super().apply(data)

    def _compute_ap(self, precision, recall):
        ap = 0.
        for t in np.arange(0., 1.1, 0.1):
            if np.sum(recall >= t) == 0:
                p = 0
            else:
                p = np.max(precision[recall >= t])
            ap += p / 11.
        return ap
