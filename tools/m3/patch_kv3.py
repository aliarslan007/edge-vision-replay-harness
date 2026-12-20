"""L13c: keep L12's JSON answer, but one person object without the {"persons":[...]} wrapper.
Prompt v2 with only the answer-form sentence changed; user text stays "Return the JSON.".
Run from ~/a2/m2:  python3 patch_kv3.py   (no harness change: the parser already accepts one object)"""
import json, pathlib
root = pathlib.Path(".")
v2 = (root / "prompts/prompt_v2.txt").read_text().strip()
old = ('Answer with JSON only, in the form {"persons": [{"upper_color": ..., "lower_color": ..., '
       '"outerwear": ..., "bag": ..., "glasses": ...}]}.')
assert old in v2
v = v2.replace("Describe every person visible in this image.", "Describe the person in this image.")
v = v.replace(old, 'Answer with JSON only, in the form {"upper_color": ..., "lower_color": ..., '
                   '"outerwear": ..., "bag": ..., "glasses": ...}.')
v = v.replace(' If nobody is visible answer {"persons": []}.', "")
(root / "prompts/prompt_v3c_obj.txt").write_text(v + "\n")
g = json.loads((root / "grammar_extra2.json").read_text())["grammar"]
lines = [l for l in g.splitlines() if l.startswith(("color", "yn"))]
person = [l for l in g.splitlines() if l.startswith("person")][0].replace("person ::=", "root ::=", 1)
(root / "grammar_obj.json").write_text(json.dumps({"grammar": "\n".join([person] + lines) + "\n"}))
from harness.schema import parse_vlm_output
print(parse_vlm_output('{"upper_color":"blue","lower_color":"black","outerwear":"no","bag":"no","glasses":"no"}'))
print(json.loads((root / "grammar_obj.json").read_text())["grammar"][:120])
print(v[:200])
print("done")
