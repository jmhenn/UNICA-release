"""The format documents name every key that the program reads or writes."""
import json
import re

from toys import FIN, POLE, quiet, run, spec
from unica.blocks import save_blocks
from unica.results import add_reference
from unica.run import build_pass
from unica.specification import _KEYS, check_spec


def test_input_format(root):
    text = (root / "docs/input_format.md").read_text()
    blocks = [b for b in re.findall(r"```json\n(.*?)```", text, re.S) if '"known"' in b]
    assert len(blocks) == 1
    check_spec(json.loads(blocks[0]))
    documented = set(re.findall(r'[`"](\w+)["`]', text))
    for level in ("specification", "verify", "classes", "line", "restriction to a line", "point"):
        missing = _KEYS[level] - documented - {"loops", "var"}          # "loops" is a note of the planner
        assert not missing, (level, missing)


def _keys(obj, stop=("spec", "params", "base", "values", "checks", "systems", "lines", "matrix", "classes", "meta")):
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if re.fullmatch(r"\w+", k):
                out.add(k)
            out |= set() if k in stop else _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _keys(v)
    return out


def test_result_format(root, tmp_path):
    documented = set(re.findall(r"`(\w+)`", (root / "docs/result_format.md").read_text()))
    s = spec(POLE, {"1": FIN}, {"I1": "1"}, checks={"I2": "1"}, normalisation={"I1": "sqrt(t-3)"})
    result, blocks = run(s), build_pass(s, 1, log=quiet)
    add_reference(result, blocks, [1, 1])
    save_blocks(tmp_path / "b.json", blocks)
    stored = json.loads((tmp_path / "b.json").read_text())
    # explained by the text of the row in which they occur
    inside = {"exponent_no_pole", "I1", "I2", "block", "kind", "label", "corners", "sense", "conditions", "free", "free_after"}
    assert not _keys(result) - documented - inside
    assert not _keys(stored) - documented - inside
