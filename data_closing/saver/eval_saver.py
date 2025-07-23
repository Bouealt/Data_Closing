from .abc_saver import ABCSaver
from ..registry import SAVER


@SAVER.register_module()
class EvalSaver(ABCSaver):
    def __init__(self, file="report.md", *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.file = file

    def save(self, data):
        with open(self.file, "w") as fp:
            fp.write("# Data-closing Evaluation Report\n")
            for evaluation in data:
                for eval_clz in evaluation:
                    eval_key = evaluation[eval_clz]
                    for eval_block_key in eval_key:
                        eval_blocks = eval_key[eval_block_key]
                        for eval_block in eval_blocks:
                            eval_block = eval_blocks[eval_block]
                            title = eval_block["title"]
                            desc = eval_block["description"]
                            text = eval_block["text"]
                            fp.write(f"## {title}\n")
                            fp.write(f"{desc}\n")
                            fp.write(f"{text}\n\n")
