"""L13: short key=value answer instead of JSON. Run once from ~/a2/m2:  python3 patch_kv.py
Writes prompts/prompt_v3_kv.txt and grammar_kv.json, and patches harness/schema.py (parser accepts
key=value) and harness/pipelines.py (user text can be set with USER_TEXT). Records stay JSON as before."""
import json, pathlib, shutil

root = pathlib.Path(".")
v2 = (root / "prompts/prompt_v2.txt").read_text().strip()
old = ('Answer with JSON only, in the form {"persons": [{"upper_color": ..., "lower_color": ..., '
       '"outerwear": ..., "bag": ..., "glasses": ...}]}.')
assert old in v2, "prompt_v2 is not the expected text"
v3 = v2.replace("Describe every person visible in this image.", "Describe the person in this image.")
v3 = v3.replace(old, "Answer on one line only, in the form: upper=<colour> lower=<colour> "
                     "outerwear=<yes/no> bag=<yes/no> glasses=<yes/no>.")
v3 = v3.replace(' If nobody is visible answer {"persons": []}.', "")
(root / "prompts/prompt_v3_kv.txt").write_text(v3 + "\n")

colors = ["black", "white", "grey", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "unknown"]
g = ('root ::= "upper=" color " lower=" color " outerwear=" yn " bag=" yn " glasses=" yn\n'
     "color ::= (" + " | ".join(f'"{c}"' for c in colors) + ")\n"
     'yn ::= ("yes" | "no" | "unknown")\n')
(root / "grammar_kv.json").write_text(json.dumps({"grammar": g}))

sp = root / "harness/schema.py"
s = sp.read_text()
if "_KV_RE" not in s:
    shutil.copy(sp, str(sp) + ".bak_l13")
    anchor = '    obj, err = _find_json(_strip_thinking(text or ""))\n'
    assert anchor in s
    s = s.replace(anchor, anchor + (
        '    if obj is None:                                   # L13: key=value answer\n'
        '        import re as _re\n'
        '        _KV_RE = _re.compile(r"upper=(\\S+)\\s+lower=(\\S+)\\s+outerwear=(\\S+)\\s+bag=(\\S+)\\s+glasses=(\\S+)")\n'
        '        m = _KV_RE.search(_strip_thinking(text or ""))\n'
        '        if m:\n'
        '            obj = {"persons": [dict(zip(["upper_color", "lower_color", "outerwear", "bag", "glasses"], m.groups()))]}\n'), 1)
    sp.write_text(s)

pp = root / "harness/pipelines.py"
s = pp.read_text()
if "USER_TEXT_ENV" not in s:
    shutil.copy(pp, str(pp) + ".bak_l13")
    a = '{"role": "user", "content": [img, {"type": "text", "text": self.USER_TEXT}]}]'
    assert a in s
    s = s.replace(a, '{"role": "user", "content": [img, {"type": "text", "text": __import__("os").environ.get("USER_TEXT", self.USER_TEXT)}]}]  # USER_TEXT_ENV', 1)
    pp.write_text(s)

from harness.schema import parse_vlm_output
print(parse_vlm_output("upper=blue lower=black outerwear=no bag=yes glasses=unknown"))
print(parse_vlm_output('{"persons":[{"upper_color":"red","lower_color":"blue","outerwear":"no","bag":"no","glasses":"no"}]}'))
print("prompt v3:\n" + v3)
print("done")
