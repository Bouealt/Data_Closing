import os
from typing import List
from jinja2 import Environment, FileSystemLoader


__TEMPLATE_DIR = os.path.dirname(os.path.abspath(__file__))
__TEMPLATE = f"{os.path.splitext(os.path.split(__file__)[1])[0]}.jinja"


def render_md_table(headers: List[str], rows: List[List[str]]) -> str:
    env = Environment(loader=FileSystemLoader(__TEMPLATE_DIR),
                      autoescape=False, trim_blocks=True, lstrip_blocks=True)
    template = env.get_template(__TEMPLATE)
    output = template.render(headers=headers, rows=rows)
    return output
