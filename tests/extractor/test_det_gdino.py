import json
from data_closing.extractor.det_extractor_gdino import DetGdinoExtractor


def test_det_gdino_extractor():
    # Initialize the extractor with dummy parameters
    extractor = DetGdinoExtractor(
        config_path="data/weights/gdino_pretrain_or_finetune_1.7w_aebs.py",
        checkpoint_path="data/weights/v1.1/gdino_pretrain_1.7w_aebs_zero_shot_59.4.pth",
        prompt="car . person .",
        classes=[{"cls_name": "car"}, {"cls_name": "person"}],
        pref_score_thr=0.3,
        device="cuda:0"
    )

    with open("data/result.json", "r") as fp:
        loader_result = json.load(fp)

    # Apply the extractor
    loader_result.update(extractor.apply(loader_result))

    with open("data/result_gdino.json", "w") as fp:
        json.dump(loader_result, fp, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    test_det_gdino_extractor()
