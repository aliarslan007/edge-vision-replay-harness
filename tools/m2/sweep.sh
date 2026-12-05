#!/usr/bin/env bash
# Resolution sweep on the host: resize every crop in crops/ to each long side, run the VLM on all of them,
# then score.  Run from the folder holding crops/, vlm_test.py, prompt_v2.txt, labels.json, score_sweep.py,
# with llama-server already running on port 8080.
set -e
SIZES="${SIZES:-512 384 256 224 192 128}"
python3 - $SIZES <<'EOF'
import cv2, glob, os, sys
files = sorted(glob.glob("crops/*.jpg") + glob.glob("crops/*.png"))
if not files:
    sys.exit("no images in crops/")
for N in map(int, sys.argv[1:]):
    os.makedirs(f"res_{N}", exist_ok=True)
    for f in files:
        im = cv2.imread(f); h, w = im.shape[:2]; s = N / max(h, w)
        if s < 1:
            im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"res_{N}/" + os.path.splitext(os.path.basename(f))[0] + ".jpg", im)
print(f"{len(files)} crops resized to: {' '.join(sys.argv[1:])}")
EOF
for N in $SIZES; do
  echo "== $N px"
  python3 vlm_test.py --images res_$N/*.jpg --think off --prompt prompt_v2.txt --out res_$N.jsonl > res_$N.log
  tail -1 res_$N.log
done
python3 score_sweep.py $SIZES
