import numpy as np
from typing import Any, Dict, List
from collections import defaultdict

from data_closing.core import utils
from .abc_accumulator import ABCAccumulator
from .. import renders
from ...registry import ACCUMULATOR


@ACCUMULATOR.register_module()
class DetectionEval(ABCAccumulator):
    CIPV_RESULT_PREFIX = "CIPV$"

    def __init__(self, from_key: str, use_07_metric=True, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.from_key = from_key
        self.use_07_metric = use_07_metric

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
            cipv_metric_name = f"{self.CIPV_RESULT_PREFIX}{metric_name}"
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
                ap = self._compute_ap(precision, recall, self.use_07_metric)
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

                    cipv_ap = self._compute_ap(cipv_precision, cipv_recall, self.use_07_metric)
                    results[cipv_metric_name] = cipv_ap
        # 1. 寻找出 IOU 类别
        non_cipv_results = {k: results[k]
                            for k in results if not k.startswith(self.CIPV_RESULT_PREFIX)}
        # 利用已有的 AP 结果，求得 mAP（按照 iou_threshold 归类）
        non_cipv_mean_ap = defaultdict(list)
        for k in non_cipv_results:
            ap_score = non_cipv_results[k]
            _, iou_type = k.split("@", 1)
            non_cipv_mean_ap[iou_type].append(ap_score)
        for iou_type in non_cipv_mean_ap:
            m_ap_name = f"mAP@{iou_type}"
            m_ap_value = np.mean(non_cipv_mean_ap[iou_type])
            non_cipv_results[m_ap_name] = m_ap_value
        # 最多会有 len(unique_ap_name) 个数据列（额外还要加上第 0 个的名称列）
        non_cipv_header, non_cipv_rows = self._make_rows(non_cipv_results)
        non_cipv_table = renders.render_md_table(headers=non_cipv_header, rows=non_cipv_rows)

        cipv_results = {k.replace(self.CIPV_RESULT_PREFIX, ""): results[k]
                        for k in results if k.startswith(self.CIPV_RESULT_PREFIX)}
        if len(cipv_results) > 0:
            # 利用已有的 AP 结果，求得 mAP（按照 iou_threshold 归类）
            cipv_mean_ap = defaultdict(list)
            for k in cipv_results:
                ap_score = cipv_results[k]
                _, iou_type = k.split("@", 1)
                cipv_mean_ap[iou_type].append(ap_score)
            for iou_type in cipv_mean_ap:
                m_ap_name = f"mAP@{iou_type}"
                m_ap_value = np.mean(cipv_mean_ap[iou_type])
                cipv_results[m_ap_name] = m_ap_value
            # 最多会有 len(unique_ap_name) 个数据列（额外还要加上第 0 个的名称列）
            cipv_header, cipv_rows = self._make_rows(cipv_results)
            cipv_table = renders.render_md_table(headers=cipv_header, rows=cipv_rows)
        else:
            cipv_table = None

        markdown_dict = {
            utils.camel_to_snake(self.__class__.__name__): {
                self.accumulator_key: {
                    "ap": {
                        "title": "Normal mAP table",
                        "description": "所有类别的 AP 测评指标",
                        "text": non_cipv_table
                    },
                    **({} if not cipv_table else {
                        "cipv_ap": {
                            "title": "CIPV mAP table",
                            "description": "下面的表格只包含了 CIPV 类别的指标",
                            "text": cipv_table
                        }
                    })
                }
            }
        }
        return markdown_dict

    def _compute_ap(self, precision, recall, use_07_metric=True):
        if use_07_metric:
            ap = 0.
            for t in np.arange(0., 1.1, 0.1):
                if np.sum(recall >= t) == 0:
                    p = 0
                else:
                    p = np.max(precision[recall >= t])
                ap += p / 11.
        else:
            mrec = np.concatenate(([0.], recall, [1.]))
            mpre = np.concatenate(([0.], precision, [0.]))

            for i in range(mpre.size - 1, 0, -1):
                mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

            i = np.where(mrec[1:] != mrec[:-1])[0]

            ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

        return ap

    def _make_rows(self, ap_results):
        unique_ap_name = sorted(list(set([s.split("@", 1)[-1] for s in ap_results])))
        unique_cls_name = sorted(list(set([s.split("@", 1)[0] for s in ap_results])))
        if "mAP" in unique_cls_name:
            unique_cls_name.remove("mAP")
            unique_cls_name.insert(0, "mAP")
        rows = []
        for clz_name in unique_cls_name:
            row = [clz_name]
            for ap_name in unique_ap_name:
                cls_ap_name = f"{clz_name}@{ap_name}"
                ap = ap_results.get(cls_ap_name, None)
                ap = "N/A" if not ap else f"{ap:.2}"
                row.append(ap)
            rows.append(row)
        # 重新把 unique_ap_name 拆解成 2 行
        header = ["IOU方式"]
        second_header = [""]
        for n in unique_ap_name:
            iou_name, iou_threshold = n.split("@")
            header.append(iou_name)
            second_header.append(f"AP@{iou_threshold}")
        rows.insert(0, second_header)
        return header, rows
