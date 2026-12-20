"""L13b: same short answer but with the full key names (upper_color=..., lower_color=...).
Run once from ~/a2/m2 after patch_kv.py:  python3 patch_kv2.py"""
import json, pathlib
root = pathlib.Path(".")
v3 = (root / "prompts/prompt_v3_kv.txt").read_text().strip()
old = "upper=<colour> lower=<colour> outerwear=<yes/no> bag=<yes/no> glasses=<yes/no>"
assert old in v3
(root / "prompts/prompt_v3b_kv.txt").write_text(v3.replace(old,
    "upper_color=<colour> lower_color=<colour> outerwear=<yes/no> bag=<yes/no> glasses=<yes/no>") + "\n")
g = json.loads((root / "grammar_kv.json").read_text())["grammar"]
g = g.replace('root ::= "upper=" color " lower=" color', 'root ::= "upper_color=" color " lower_color=" color')
assert "upper_color=" in g
(root / "grammar_kv2.json").write_text(json.dumps({"grammar": g}))
sp = root / "harness/schema.py"
s = sp.read_text()
a = 'r"upper=(\\S+)\\s+lower=(\\S+)'
if a in s:
    s = s.replace(a, 'r"upper(?:_color)?=(\\S+)\\s+lower(?:_color)?=(\\S+)', 1)
    sp.write_text(s)
assert "upper(?:_color)?=" in sp.read_text()
from harness.schema import parse_vlm_output
print(parse_vlm_output("upper_color=blue lower_color=black outerwear=no bag=yes glasses=no"))
print(parse_vlm_output("upper=blue lower=black outerwear=no bag=yes glasses=no"))
print((root / "prompts/prompt_v3b_kv.txt").read_text()[:160])
print("done")
