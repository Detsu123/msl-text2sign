#!/usr/bin/env bash
# Ubuntu: ХАДМАЛГҮЙ бичлэгийг (жишээ нь Мөнх Тунх) эхнээс нь дуустал боловсруулна.
# Хадмалын оронд Whisper (asr.py) дуунаас текст гаргана. ELAN дээр ЗААВАЛ засна.
#
#   cd ~/msl && bash msl_tools/run_nosub.sh "https://www.youtube.com/watch?v=XXXX" [нэр]
#   cd ~/msl && bash msl_tools/run_nosub.sh munkh_tunkh_20261108_001        # аль хэдийн татсан бол
#
# Анх удаа crop preset байхгүй бол preview зураг гаргаад зогсоно. Хэлмэрчийн хайрцгийг олоод:
#   python msl_tools/crop.py <VID> --box X Y W H --save-preset munkh_tunkh
# гэж хадгалаад, дээрх командыг VID-ээр нь дахин ажиллуулна.
#
# Тохиргоо (орчны хувьсагч):
#   SRC=munkh_tunkh  PRESET=munkh_tunkh  MODEL=medium  DEVICE=cpu|cuda
#   HF=<HuggingFace монгол Whisper загвар>  PROMPT="Мөнх, Тунх"  START=00:00:30  END=00:12:00
#   VOCALS=1 (default: demucs-ээр хөгжмийг салгана; 0 бол унтраана)  REMOTE=gdrive2
set -euo pipefail
ARG="$1"; WHO="${2:-mongontulkhuur}"
SRC="${SRC:-munkh_tunkh}"; PRESET="${PRESET:-munkh_tunkh}"
MODEL="${MODEL:-medium}"; DEVICE="${DEVICE:-cpu}"; PROMPT="${PROMPT:-Мөнх, Тунх}"
export MSL_DATA="${MSL_DATA:-$HOME/msl-data}"
cd "$(dirname "$0")/.."

if [[ "$ARG" =~ ^[a-z_]+_[0-9]{8}_[0-9]{3}$ ]]; then
  VID="$ARG"
else
  D=$(python -m yt_dlp --print upload_date --remote-components ejs:github "$ARG" 2>/dev/null | tail -1 || true)
  [[ "$D" =~ ^[0-9]{8}$ ]] || D=$(date +%Y%m%d)
  RAW="$MSL_DATA/00_raw/$SRC"
  BEFORE=$(ls "$RAW" 2>/dev/null || true)
  python msl_tools/download.py --source "$SRC" --date "$D" --url "$ARG" --who "$WHO"
  VID=$(comm -13 <(echo "$BEFORE" | sort) <(ls "$RAW" | sort) | head -1)
  [ -z "$VID" ] && { echo "АЛДАА: шинэ бичлэг үүссэнгүй"; exit 1; }
fi
echo "== VID=$VID"

if ! python -c "import json,sys;sys.exit(0 if sys.argv[2] in json.load(open(sys.argv[1])) else 1)" \
     "$MSL_DATA/crop_presets.json" "$PRESET" 2>/dev/null; then
  python msl_tools/crop.py "$VID" --preview --time "${PREVIEW_T:-120}"
  echo
  echo "== '$PRESET' preset алга. Preview зургаас хэлмэрчийн хайрцгийг олоод:"
  echo "   python msl_tools/crop.py $VID --box X Y W H --save-preset $PRESET"
  echo "   bash msl_tools/run_nosub.sh $VID"
  exit 0
fi

CROP_ARGS=(--preset "$PRESET")
[ -n "${START:-}" ] && CROP_ARGS+=(--start "$START")
[ -n "${END:-}" ] && CROP_ARGS+=(--end "$END")
python msl_tools/crop.py "$VID" "${CROP_ARGS[@]}"

ASR_ARGS=(--model "$MODEL" --device "$DEVICE" --prompt "$PROMPT")
[ -n "${HF:-}" ] && ASR_ARGS+=(--hf "$HF")
[ "${VOCALS:-1}" = "1" ] && ASR_ARGS+=(--vocals)
python msl_tools/asr.py "$VID" "${ASR_ARGS[@]}"
python msl_tools/make_eaf.py "$VID"

nohup sh -c "python msl_tools/extract_pose.py '$VID' --workers 2 && rclone copy '$MSL_DATA' ${REMOTE:-gdrive2}:MSL_Mongon/msl-data --filter '- 00_raw/**/video.mp4' --filter '+ 00_raw/*/$VID/**' --filter '+ 01_interim/*/$VID/**' --filter '+ 02_annotations/*/$VID.eaf' --filter '- **'" \
  > "pose_$VID.log" 2>&1 &
echo "== Pose ард ажиллаж байна. Явц:  tail -f pose_$VID.log"
echo "== asr.srt автомат текст тул $MSL_DATA/02_annotations/$SRC/$VID.eaf-г ELAN дээр засна уу."
