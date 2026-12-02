"""Монгол текст нормчлол (өгүүллийн IV бүлгийн 6-р хэсэг).

1) тэмдэгт: латин хэлбэртэй кирилл үсэг, хуучин ө/ү кодчлол
2) тоо: үгээр бичих (2025 оны -> хоёр мянга хорин таван оны)
3) огноо, цаг: 2025.10.31 -> хоёр мянга хорин таван оны аравдугаар сарын гучин нэгний; 14:30 -> арван дөрвөн цаг гучин минут
4) товчлол: ABBREV толинд байгааг бүтэн нэрээр нь солих (хоосон бол хэвээр үлдээнэ)
5) урт өгүүлбэрийг хуваах: split_long() (зөвхөн generate.py-д)
Сургалт ба ашиглалтын үед ижил функцийг хэрэглэнэ.
"""
import re
import unicodedata

LATIN2CYR = str.maketrans({"a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
                           "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
                           "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У"})
OLD_CHARS = str.maketrans({"є": "ө", "Є": "Ө", "ї": "ү", "Ї": "Ү", "ѳ": "ө", "Ѳ": "Ө", "ұ": "ү", "Ұ": "Ү"})
CYR = re.compile(r"[А-Яа-яЁёӨөҮү]")

ABBREV = {}  # жишээ: {"УИХ": "Улсын Их Хурал"}. Хоосон бол товчлолыг хэвээр нь үлдээнэ.

ONES = ["", "нэг", "хоёр", "гурав", "дөрөв", "тав", "зургаа", "долоо", "найм", "ес"]
ONES_A = ["", "нэг", "хоёр", "гурван", "дөрвөн", "таван", "зургаан", "долоон", "найман", "есөн"]
TENS = ["", "арав", "хорь", "гуч", "дөч", "тавь", "жар", "дал", "ная", "ер"]
TENS_A = ["", "арван", "хорин", "гучин", "дөчин", "тавин", "жаран", "далан", "наян", "ерэн"]
SCALES = [(10 ** 9, "тэрбум"), (10 ** 6, "сая"), (1000, "мянга")]
MONTHS = ["", "нэгдүгээр", "хоёрдугаар", "гуравдугаар", "дөрөвдүгээр", "тавдугаар", "зургаадугаар",
          "долдугаар", "наймдугаар", "есдүгээр", "аравдугаар", "арван нэгдүгээр", "арван хоёрдугаар"]


def _below_1000(n, attr):
    """0 < n < 1000. attr=True бол сүүлийн үгийг тодотгол хэлбэрээр (таван, арван) бичнэ."""
    words = []
    h, rest = divmod(n, 100)
    if h:
        if h > 1:
            words.append(ONES_A[h])
        words.append("зуун" if (rest or attr) else "зуу")
    t, o = divmod(rest, 10)
    if t:
        words.append(TENS_A[t] if (o or attr) else TENS[t])
    if o:
        words.append(ONES_A[o] if attr else ONES[o])
    return words


def num2words(n, attr=False):
    """Бүхэл тоог монгол үгээр. attr=True: дараа нь нэр үг ирэх үеийн хэлбэр."""
    if n == 0:
        return "тэг"
    if n < 0:
        return "хасах " + num2words(-n, attr)
    words = []
    for value, name in SCALES:
        q, n = divmod(n, value)
        if q:
            if q > 1 or value > 1000:
                words += _below_1000(q, True)
            words.append(name if n or not attr else (name + "н" if name == "мянга" else name))
    if n:
        words += _below_1000(n, attr)
    return " ".join(words)


def _ordinal(n):
    w = num2words(n).split()
    last = {"долоо": "дол"}.get(w[-1], w[-1])
    back = re.search(r"[аоуяё]", last) and not re.search(r"[эөүеи]", last)
    w[-1] = last + ("дугаар" if back or last == "хоёр" else "дүгээр")
    return " ".join(w)


def _decimal(intpart, frac):
    k = len(frac)
    denom = {1: "аравны", 2: "зууны", 3: "мянганы"}.get(k)
    if denom is None:
        return num2words(int(intpart)) + " цэг " + " ".join(num2words(int(d)) for d in frac)
    return f"{num2words(int(intpart))} бүхэл {denom} {num2words(int(frac))}"


def _date(y, m, d):
    # өдрийг цифрээр үлдээж, дараагийн дүрэм нөхцөлийн хамт үгээр бичнэ
    return f"{num2words(int(y), True)} оны {MONTHS[int(m)]} сарын {int(d)}"


def normalize(text):
    text = unicodedata.normalize("NFC", text or "")
    text = text.translate(OLD_CHARS)
    # кирилл үгийн доторх латин хэлбэртэй үсгийг засна
    text = re.sub(r"\S+", lambda m: m.group(0).translate(LATIN2CYR) if CYR.search(m.group(0)) else m.group(0), text)
    for k, v in ABBREV.items():
        text = re.sub(rf"\b{re.escape(k)}\b", v, text)
    text = re.sub(r"\b(\d{4})[.\-/](\d{1,2})[.\-/](\d{1,2})\b",
                  lambda m: _date(*m.groups()) if 1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(3)) <= 31
                  else m.group(0), text)
    def _time(m):
        h, mi, suf = int(m.group(1)), int(m.group(2)), m.group(4)
        end = {"т": "ад", "ийн": "ын", "аас": "аас"}.get(suf or "", "")
        return f"{num2words(h, True)} цаг {num2words(mi, True)} минут{end}"
    text = re.sub(r"\b(\d{1,2}):(\d{2})\b(\s*цаг(т|ийн|аас)?\b)?", _time, text)
    text = re.sub(r"(\d+)[.,](\d+)\s*%", lambda m: _decimal(*m.groups()) + " хувь", text)
    text = re.sub(r"(\d+)\s*%", lambda m: num2words(int(m.group(1)), True) + " хувь", text)
    text = re.sub(r"(\d+)\s*-?\s*(?:р|дугаар|дүгээр)\b", lambda m: _ordinal(int(m.group(1))), text)
    text = re.sub(r"(?<![\d.,])(\d+)[.,](\d+)(?![\d.,])", lambda m: _decimal(*m.groups()), text)
    text = re.sub(r"(\d{1,3}(?: \d{3})+)(?!\d)", lambda m: m.group(1).replace(" ", ""), text)

    def _int(m):
        n = int(m.group(1))
        after = m.string[m.end():]
        suffix = re.match(r"-([А-Яа-яӨөҮү]+)", after)
        if suffix:
            w = num2words(n, True).split()
            suf = suffix.group(1)
            if w[-1] == "нэг" and suf.startswith("нд"):
                w[-1] = "нэгэ"
            elif w[-1].endswith("н") and suf.startswith("н"):
                w[-1] = w[-1][:-1]
            return " ".join(w) + "\x00"
        attr = bool(re.match(r"\s+[А-Яа-яЁёӨөҮү]", after))
        return num2words(n, attr)
    text = re.sub(r"(?<![\w])(\d+)(?!\d)", _int, text)
    text = text.replace("\x00-", "").replace("\x00", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_long(text, max_words=25):
    """25-аас олон үгтэй өгүүлбэрийг таслал, холбоос үгээр хуваана."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    parts, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= 8 and (w.endswith(",") or w in ("ба", "болон", "мөн", "харин", "тул")):
            parts.append(" ".join(cur))
            cur = []
        elif len(cur) >= max_words:
            parts.append(" ".join(cur))
            cur = []
    if cur:
        parts.append(" ".join(cur))
    return parts


if __name__ == "__main__":
    for s in ["2025 оны 10 дугаар сарын 31-нд", "Үнэ 5% өссөн", "14:30 цагт", "1 500 000 төгрөг", "3.5 хувь",
              "2025.10.31-ний мэдээ", "Улаанбаатарт 12 сургууль"]:
        print(s, "->", normalize(s))
