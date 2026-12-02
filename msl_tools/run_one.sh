#!/usr/bin/env bash
# Ubuntu: нэг YouTube бичлэгийг эхнээс нь дуустал боловсруулна.
#   cd ~/msl && bash msl_tools/run_one.sh "https://www.youtube.com/live/XXXX" [нэр]
# Хадмалгүй бол татахгүй. Pose ард ажиллаж, дуусахаар ЗӨВХӨН ЭНЭ бичлэгийг Drive руу хуулна (video.mp4-ээс бусад).
# Drive-ийн remote: REMOTE=gdrive2 (default). Өөр бол: REMOTE=gdrive bash msl_tools/run_one.sh ...
set -euo pipefail
URL="$1"; WHO="${2:-mongontulkhuur}"; SRC="${SRC:-mnb_tsagiin_khurd}"; PRESET="${PRESET:-mnb}"
export MSL_DATA="${MSL_DATA:-$HOME/msl-data}"
cd "$(dirname "$0")/.."

ID=$(python -c "import re,sys;m=re.search(r'(?:v=|live/|youtu\.be/|shorts/)([\w-]{11})',sys.argv[1]);print(m.group(1) if m else '')" "$URL")
[ -z "$ID" ] && { echo "АЛДАА: холбоосноос video id олдсонгүй"; exit 1; }
URL="https://www.youtube.com/watch?v=$ID"

echo "== Хадмал шалгаж байна..."
if ! python -m yt_dlp --list-subs --remote-components ejs:github "$URL" 2>/dev/null | grep -qE "^mn"; then
  echo "АЛДАА: монгол хадмал алга. Өөр бичлэг сонгоно уу."; exit 1
fi
D=$(python -m yt_dlp --print upload_date --remote-components ejs:github "$URL" 2>/dev/null | tail -1)
[[ "$D" =~ ^[0-9]{8}$ ]] || { echo "АЛДАА: огноо олдсонгүй ($D)"; exit 1; }

RAW="$MSL_DATA/00_raw/$SRC"
BEFORE=$(ls "$RAW" 2>/dev/null || true)
python msl_tools/download.py --source "$SRC" --date "$D" --url "$URL" --who "$WHO"
VID=$(comm -13 <(echo "$BEFORE" | sort) <(ls "$RAW" | sort) | head -1)
[ -z "$VID" ] && { echo "АЛДАА: шинэ бичлэг үүссэнгүй"; exit 1; }
echo "== VID=$VID"

python msl_tools/crop.py "$VID" --preset "$PRESET"
python msl_tools/clean_subs.py "$VID"
python msl_tools/make_eaf.py "$VID"
nohup sh -c "python msl_tools/extract_pose.py '$VID' --workers 2 && rclone copy '$MSL_DATA' ${REMOTE:-gdrive2}:MSL_Mongon/msl-data --filter '- 00_raw/**/video.mp4' --filter '+ 00_raw/*/$VID/**' --filter '+ 01_interim/*/$VID/**' --filter '+ 02_annotations/*/$VID.eaf' --filter '- **'" \
  > "pose_$VID.log" 2>&1 &
echo "== Pose ард ажиллаж байна. Явц:  tail -f pose_$VID.log"
