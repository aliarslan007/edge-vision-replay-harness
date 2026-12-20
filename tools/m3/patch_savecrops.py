"""Save every image actually sent to the VLM (SAVE_CROPS=<folder>), named by frame id. Off unless set.
Run once from ~/a2/m2:  python3 patch_savecrops.py"""
import pathlib, shutil
pp = pathlib.Path("harness/pipelines.py")
s = pp.read_text()
a = '        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.q])\n'
if "SAVE_CROPS" not in s:
    assert a in s, "pipelines.py describe_frame is not the expected version"
    shutil.copy(pp, str(pp) + ".bak_savecrops")
    s = s.replace(a, a + (
        '        _sc = __import__("os").environ.get("SAVE_CROPS")   # SAVE_CROPS\n'
        '        if _sc:\n'
        '            __import__("os").makedirs(_sc, exist_ok=True)\n'
        '            cv2.imwrite(f"{_sc}/{frame.frame_id:06d}.jpg", img)\n'), 1)
    pp.write_text(s)
import harness.pipelines
print("patched, imports ok")
