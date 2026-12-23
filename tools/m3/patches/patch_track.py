"""Crowd fix, two parts. Run once from ~/a2/m2:  python3 patch_track.py
1. PER_TRACK=1 (harness/pipelines.py): when the gate confirms several people in the same frame, the VLM gets the
   LARGEST person's own box (not the union box of everyone), and every other new person gets an immediate stub
   record ("logged, not described"). Before: one record per frame, however many people were new.
2. SCORE_MATCH=one_to_one (harness/scoring.py): a record is credited to a person in view who has no record yet
   (the most recently arrived one); only when everyone in view already has one is it a duplicate.
   Default scoring (time only) is unchanged; report both."""
import pathlib, shutil

pp = pathlib.Path("harness/pipelines.py")
s = pp.read_text()
a = ("        if self.gate is not None and not self._run_gate(frame):\n"
     "            return True                              # consumed by the gate: not a drop\n")
if "PER_TRACK" not in s:
    assert a in s, "pipelines.py offer() is not the expected version"
    shutil.copy(pp, str(pp) + ".bak_track")
    s = s.replace(a, a + (
        '        if self.gate is not None and __import__("os").environ.get("PER_TRACK") == "1":   # PER_TRACK\n'
        '            trs = list(getattr(self.gate, "last_sent", None) or [])\n'
        '            if len(trs) > 1:\n'
        '                area = lambda t: (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1])\n'
        '                trs.sort(key=area, reverse=True)\n'
        '                frame.meta["bbox"] = [int(v) for v in trs[0]["box"]]   # describe the largest person only\n'
        '                for t in trs[1:]:\n'
        '                    self.ctx.post_output(frame, None, persons=[{k: "unknown" for k in ATTRS}], parse_ok=True,\n'
        '                                         error=f"stub: logged, not described (extra track {t[\'tid\']})")\n'), 1)
    pp.write_text(s)

sp = pathlib.Path("harness/scoring.py")
s = sp.read_text()
b = ("        v = min(cands, key=lambda v: 0 if v[\"start_s\"] <= ts <= v[\"end_s\"] else\n"
     "                min(abs(ts - v[\"start_s\"]), abs(ts - v[\"end_s\"])))\n")
if "SCORE_MATCH" not in s:
    assert b in s, "scoring.py is not the expected version"
    shutil.copy(sp, str(sp) + ".bak_track")
    s = s.replace(b, (
        '        if __import__("os").environ.get("SCORE_MATCH") == "one_to_one":   # SCORE_MATCH\n'
        '            free = [v for v in cands if not per_visit.get(v["visit_id"])]\n'
        '            if free:\n'
        '                before = [v for v in free if v["start_s"] <= ts]\n'
        '                v = max(before, key=lambda v: v["start_s"]) if before else min(free, key=lambda v: v["start_s"])\n'
        '                per_visit[v["visit_id"]].append(r)\n'
        '                continue\n') + b, 1)
    sp.write_text(s)

import harness.pipelines, harness.scoring
print("patched, imports ok")
