"""Stub records: when the bounded queue evicts a person's frame (drop_oldest), still post a record for it with
every attribute "unknown" (error = "stub: logged, not described"). Off unless STUB_RECORDS=1.
Run once from ~/a2/m2:  python3 patch_stub.py"""
import pathlib, shutil
pp = pathlib.Path("harness/pipelines.py")
s = pp.read_text()
a = '                evicted = self._q.popleft()\n                self.ctx.drop(evicted, "evicted_oldest")\n'
if "STUB_RECORDS" not in s:
    assert a in s, "pipelines.py is not the expected version"
    shutil.copy(pp, str(pp) + ".bak_stub")
    s = s.replace(a, a + (
        '                if __import__("os").environ.get("STUB_RECORDS") == "1":   # STUB_RECORDS: logged, not described\n'
        '                    self.ctx.post_output(evicted, None, persons=[{k: "unknown" for k in ATTRS}],\n'
        '                                         parse_ok=True, error="stub: logged, not described")\n'), 1)
    pp.write_text(s)
import importlib, harness.pipelines
print("patched, imports ok")
