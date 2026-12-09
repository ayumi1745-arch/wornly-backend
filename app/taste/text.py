"""埋め込み用の英文の後処理。"""
import re

# 英文から取り除く服の種類の語（種類は category の列で扱い、埋め込みが種類でそろわないようにする）
_GARMENT = (r"\b(dress(es)?|maxi dress|mini dress|midi dress|gown|skirt|skirts|pants|trousers|jeans|leggings|joggers|"
            r"shorts|top|tops|blouse|shirt|t-?shirt|tee|tank( top)?|camisole|cami|sweater|cardigan|hoodie|sweatshirt|"
            r"pullover|jumper|jacket|coat|parka|blazer|vest|outerwear|romper|jumpsuit|overalls|knitwear)\b")
_GARMENT_RE = re.compile(_GARMENT, re.I)


def strip_garment_words(text: str) -> str:
    t = _GARMENT_RE.sub("", text)
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r",\s*,+", ",", t)
    return re.sub(r"\s{2,}", " ", t).strip(" ,")
