"""YouTube-ээс хүний бичсэн монгол хадмал (CC mn) бүхий бичлэгүүдийг олно.

  python msl_tools\\find_subs.py                                   # "Цагийн хүрд" гэж хайна (шинэ нь эхэндээ)
  python msl_tools\\find_subs.py "https://www.youtube.com/@CHANNEL/videos" --n 40
  python msl_tools\\find_subs.py "ytsearchdate40:Цагийн хүрд дохионы хэл"

[CC mn] = хүний бичсэн хадмал (хамгийн сайн), [auto ] = YouTube-ийн автомат, [-    ] = хадмалгүй.
"""
import argparse

import yt_dlp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", default="ytsearchdate30:Цагийн хүрд")
    ap.add_argument("--n", type=int, default=30, help="хэдэн бичлэг шалгах")
    ap.add_argument("--browser", help="chrome/edge/firefox: YouTube хаавал нэвтэрсэн эрхээр")
    a = ap.parse_args()
    base = {"quiet": True, "no_warnings": True, "skip_download": True}
    if a.browser:
        base["cookiesfrombrowser"] = (a.browser,)
    with yt_dlp.YoutubeDL({**base, "extract_flat": True, "playlistend": a.n}) as y:
        info = y.extract_info(a.url, download=False)
    entries = list(info.get("entries") or [info])[: a.n]
    good = []
    with yt_dlp.YoutubeDL(base) as y:
        for i, e in enumerate(entries, 1):
            url = e.get("webpage_url") or e.get("url") or ""
            if not url.startswith("http"):
                url = f"https://www.youtube.com/watch?v={e.get('id')}"
            try:
                v = y.extract_info(url, download=False)
            except Exception as ex:
                print(f"  {i:2d}. ! {(e.get('title') or '')[:60]}  ({str(ex)[:70]})")
                continue
            cc = [k for k in (v.get("subtitles") or {}) if k.startswith("mn")]
            auto = any(k.startswith("mn") for k in (v.get("automatic_captions") or {}))
            tag = "CC mn" if cc else ("auto" if auto else "-")
            d = v.get("upload_date") or "????????"
            m = (v.get("duration") or 0) / 60
            print(f"  {i:2d}. [{tag:5}] {d} {m:4.0f}м  {(v.get('title') or '')[:60]}")
            if cc:
                good.append((d, v.get("webpage_url") or url))
    print(f"\nХүний бичсэн монгол хадмалтай: {len(good)}")
    for d, u in good:
        print(f'  python msl_tools\\download.py --source mnb_tsagiin_khurd --date {d} --url "{u}"')


if __name__ == "__main__":
    main()
