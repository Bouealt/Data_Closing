import numpy as np

from typing import Any, Dict, List, Tuple

from data_closing.core import utils
from .abc_evaluator import ABCEvaluator
from ...registry import EVALUATOR


@EVALUATOR.register_module()
class PrecisionRecallGenerator(ABCEvaluator):
    BUILTIN_IOU_PARAMS = {
        "RIOU": {
            "name": "riou",
            "alpha": 1,  # 控制 W
            "beta": 1 / 2  # 控制 H
        },
        "PIOU": {
            "name": "piou",
            "alpha": 2,
            "beta": 1
        },
        "IOU": {
            "name": "iou",
            "alpha": 1,
            "beta": 1
        }
    }

    def __init__(
            self,
            pred_source: str,
            gt_source: str,
            params: Dict[str, Any],
            *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pred_source = pred_source
        self.gt_source = gt_source
        self.params = params
        self.clazzes = list(self.params.keys())
        self.clazzes_name2idx = {n: i for (i, n) in enumerate(self.clazzes)}
        self.clazzes_idx2name = {i: n for (i, n) in enumerate(self.clazzes)}

    def apply(self, data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:  # type: ignore
        preds = find_by_str(self.pred_source, data)
        gts = find_by_str(self.gt_source, data)
        # 将两者按照 frame_id 进行配对
        preds_map = {item["frame_id"]: item for item in preds}  # type: ignore
        frame_results = []
        for g in gts:
            frame_id = g["frame_id"]  # type: ignore
            if frame_id in preds_map:
                p = preds_map[frame_id]
                tmp_pred_rois: List[Dict] = p["det_roi"]  # type: ignore
                tmp_gt_rois: List[Dict] = g["det_roi"]  # type: ignore

                pred_rois = []
                for r in tmp_pred_rois:
                    if (name := r["cls_name"]) and name in self.clazzes:
                        r["cls_idx"] = self.clazzes_name2idx[name]
                        pred_rois.append(r)
                gt_rois = []
                for r in tmp_gt_rois:
                    if (name := r["cls_name"]) and name in self.clazzes:
                        r["cls_idx"] = self.clazzes_name2idx[name]
                        gt_rois.append(r)
                # 帧头解析出的 det_roi 格式为 {x, y, w, h, score, cls_idx, attr, cls_name, is_cipv}
                # 感知增强出来的 det_roi 为 {x, y, w, h, score, cls_idx, cls_name, attr}
                result = self._compute_frame_tp_fp((pred_rois, gt_rois))
                frame_results.append(result)
        return {
            utils.camel_to_snake(self.__class__.__name__): {
                self.evaluator_key: frame_results
            }
        }

    def _compute_frame_tp_fp(self, pair):
        """通过扫描每帧 pred 和 gt 的结果，计算 TP(FP)

        Args:
            pair (tuple): (preds, gts)

        Raises:
            ValueError: 配置文件中指定了未定义的 iou 名称

        Returns:
            list: 当前帧每个类型的 tp、score、gt 数量等
        """
        preds, gts = pair

        results = []

        for name, param in self.params.items():
            pred_clz = [it for it in preds if it["cls_name"] == name]
            gt_clz = [it for it in gts if it["cls_name"] == name]
            pred_clz_sorted = sorted(pred_clz, key=lambda p: p["score"], reverse=True)
            pred_clz_scores = [it["score"] for it in pred_clz_sorted]
            pred_clz_is_cipv = [it["is_cipv"] for it in pred_clz_sorted]

            iou_methods = param["iou_methods"]
            iou_thresholds = param["iou_thresholds"]
            compute_cipv = param.get("compute_cipv", False)

            metrics_result = []
            for method in iou_methods:
                if isinstance(method, str):
                    if method not in self.BUILTIN_IOU_PARAMS:
                        raise ValueError(
                            f"method: {method} is not built in iou method, please define it by yourself")
                    method = self.BUILTIN_IOU_PARAMS[method.upper()]
                method_name = method["name"]
                method_alpha = method.get("alpha", 1.0)
                method_beta = method.get("beta", 1.0)
                for threshold in iou_thresholds:
                    tp_or_not = [0] * len(pred_clz_sorted)  # 1 为 tp，0 为 fp
                    matched_gt = [False] * len(gt_clz)
                    for i, p in enumerate(pred_clz_sorted):
                        best_iou, best_gt = -1, -1
                        for j, gt in enumerate(gt_clz):
                            if matched_gt[j]:
                                continue
                            iou = iou_functions(p, gt, alpha=method_alpha, beta=method_beta)
                            if iou > best_iou:
                                best_iou, best_gt = iou, j
                        if best_iou >= threshold and best_gt >= 0:
                            tp_or_not[i], matched_gt[best_gt] = 1, True
                        else:
                            tp_or_not[i] = 0
                    metric_name = f"{name}@{method_name}@{threshold:.2}"
                    metrics_result.append({metric_name: tp_or_not})
            result = {"cls_name": name,
                      "score": pred_clz_scores,
                      "metric": metrics_result,
                      "gt_num": len(gt_clz)}
            if compute_cipv:
                result["is_cipv"] = pred_clz_is_cipv
            result["compute_cipv"] = compute_cipv
            results.append(result)
        return results


def find_by_str(find_str: str, data: Dict[str, Any]):
    find_strs = find_str.split(".")
    for f in find_strs:
        has_key = f in data
        data = data[f]
    return data


def iou_functions(a, b, alpha=1, beta=1) -> float:
    def lmb_xywh2xyxy(it) -> Tuple[float, float, float, float]:
        x1 = it["x"]
        y1 = it["y"]
        # @20250722 liuyu 这里 x2、y2 的计算修改成 -1（数值稳定性相关的考虑。详情见 issue 3）
        x2 = x1 + it["w"] - 1
        y2 = y1 + it["h"] - 1
        return x1, y1, x2, y2
    a_box = lmb_xywh2xyxy(a)
    b_box = lmb_xywh2xyxy(b)
    inter_xmin = np.maximum(a_box[0], b_box[0])
    inter_ymin = np.maximum(a_box[1], b_box[1])
    inter_xmax = np.minimum(a_box[2], b_box[2])
    inter_ymax = np.minimum(a_box[3], b_box[3])

    a_w , a_h = a_box[2] - a_box[0], a_box[3] - a_box[1]
    b_w , b_h = b_box[2] - b_box[0], b_box[3] - b_box[1]

    delta_w = np.maximum(inter_xmax - inter_xmin, 0) + 1e-8
    delta_h = np.maximum(inter_ymax - inter_ymin, 0) + 1e-8

    # @20250722 liuyu iou 计算的方式改为和鹏浩提供的代码一致（alpha/beta 取倒数）
    iou_reverse = (b_w / delta_w) ** (1 / alpha) * (b_h / delta_h) ** (1 / beta) + \
        (a_w / delta_w) ** (1 / alpha) * (a_h / delta_h) ** (1 / beta) - 1
    iou = 1 / iou_reverse
    return iou
