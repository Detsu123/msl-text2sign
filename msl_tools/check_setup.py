"""Компьютер бэлэн эсэхийг шалгана:  python check_setup.py"""
import shutil
import sys

problems = []
if sys.version_info[:2] not in [(3, 10), (3, 11)]:
    problems.append(f"Python {sys.version.split()[0]} байна. 3.11 (эсвэл 3.10) хэрэгтэй.")
for tool in ("ffmpeg", "ffprobe"):
    if shutil.which(tool) is None:
        problems.append(f"{tool} олдсонгүй (PATH-д нэмэх).")
for mod, pkg in [("mediapipe", "mediapipe==0.10.21"), ("pose_format", "pose-format"),
                 ("pympi", "pympi-ling"), ("yt_dlp", "yt-dlp"), ("cv2", "opencv-python-headless"),
                 ("numpy", "numpy<2")]:
    try:
        __import__(mod)
    except Exception as e:
        problems.append(f"{mod} импортлогдсонгүй ({e}). Суулгах: pip install \"{pkg}\"")
try:
    import pose_format.utils.holistic  # noqa: F401  mediapipe хувилбар таарч байгааг шалгана
except Exception as e:
    problems.append(f"pose_format + mediapipe таарахгүй байна: {e}")

if problems:
    print("Асуудал олдлоо:\n - " + "\n - ".join(problems))
    sys.exit(1)
print("✔ Бүх зүйл бэлэн. Ажлаа эхэлж болно!")
