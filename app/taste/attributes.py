"""服を読み取る要素の一覧（設計 v3 の 3 章）。

ここに書いた順番・選択肢から、Gemini の構造化出力のスキーマ（ai.py）と、
好みの重み・点の付け方（engine.py）の両方が作られる。
値は英語の短いキーで保存し、日本語名は labels で持つ（説明を直しても、前のデータと比べられるように）。
順番のある要素は、values の並び順を 0, 1, 2… として使う。
"""
from dataclasses import dataclass, field

UNKNOWN = "unknown"   # 写真から読めない
NA = "n/a"            # その種類では数えない（パンツの肌の見え方など）。保存時に付ける

TOPS_LIKE = ("トップス", "ニット・スウェット", "アウター")
SKIRT_LIKE = ("ワンピース", "スカート")


@dataclass(frozen=True)
class Attr:
    key: str                         # 保存に使う名前
    label: str                       # 日本語の名前
    values: tuple[str, ...]          # 選択肢のキー（unknown は自動で足す）
    labels: tuple[str, ...]          # 選択肢の日本語名（values と同じ順）
    ordered: bool                    # 順番があるか（隣の値は部分一致として扱う）
    hint: str                        # Gemini への説明（キー＝見て分かる手がかり、unknown の条件）
    per_category: bool = False       # 同じ種類の服どうしでだけ比べるか
    applies_to: tuple[str, ...] = () # 数える種類（空ならすべて）。それ以外は NA
    cap: float = 1.0                 # 重みの上限（写真の種類でずれが残る要素は 0.5）
    seasonal: tuple[str, ...] = field(default=())  # 季節で偏る値（一致しても半分だけ数える）

    def applies(self, category: str) -> bool:
        return not self.applies_to or category in self.applies_to


ATTRS: list[Attr] = [
    Attr("vividness", "色の鮮やかさ",
         ("achromatic", "low", "deep", "high"), ("無彩色", "低い", "中くらい・深い", "高い"), ordered=True,
         hint="服の色だけで判断し、写真の照明・フィルターは無視する。achromatic=黒・白・グレーだけ。"
              "low=ベージュ・生成り・キャメル・カーキ・くすんだ色・パステル。deep=ネイビー・デニムの青・ボルドー・深緑など濃く落ち着いた色。"
              "high=赤・黄・ピンク・青などの鮮やかな原色。2 色以上なら面積の大きい色で選ぶ"),
    Attr("brightness", "明るさ", ("light", "mid", "dark"), ("明るい", "中間", "暗い"), ordered=True,
         per_category=True,
         hint="服全体の色の明るさ。light=白・淡い色、dark=黒・濃紺・濃い茶、その間は mid"),
    Attr("pattern", "柄の強さ", ("solid", "subtle", "bold"), ("無地", "控えめ", "はっきり"), ordered=True,
         hint="solid=無地。subtle=細いストライプ・小花・ワンポイント・2 色の切り替え。"
              "bold=大柄・総柄・大きいロゴやプリント・はっきり違う 3 色以上"),
    Attr("texture", "素材感", ("smooth", "glossy", "textured", "fuzzy", "crisp"),
         ("なめらか", "つや・とろみ", "凹凸", "起毛・ふわふわ", "ハリ・硬い"), ordered=False, cap=0.5,
         seasonal=("fuzzy",),
         hint="生地の表面の見た目。glossy=光を反射する筋が見える（サテン・合皮の光沢・とろみのある生地）。"
              "textured=編み目・畝・凹凸がはっきり見える（リブ・ケーブル・ツイード・ワッフル）。"
              "fuzzy=毛足が見える（ボア・フリース・ファー・モヘア）。crisp=ハリがあり硬い（デニム・レザー・ナイロン・チノ）。"
              "smooth=どれにも当たらない平らな生地（普通のニットやカットソーも smooth）。迷ったら smooth。"
              "写真が粗く表面がまったく見えなければ unknown"),
    Attr("sweet_edgy", "甘辛", ("sweet", "neutral", "edgy"), ("甘い", "中間", "辛い"), ordered=True,
         hint="この服だけを見て、合わせている服や背景は考えない。手がかり欄に書いた甘い要素・辛い要素を数えて決める。"
              "sweet=甘い要素（フリル・リボン・レース・パフ袖・花柄）が 2 つ以上。"
              "edgy=辛い要素（レザー・金具・黒の硬い生地・メンズっぽい仕立て）が 1 つ以上で、甘い要素が 1 つ以下。"
              "それ以外は neutral"),
    Attr("formality", "きちんと度", ("lounge", "casual", "polished", "dressy"),
         ("スポーツ・部屋着", "カジュアル", "きれいめ", "ドレス"), ordered=True,
         hint="服そのものの仕立てで決め、合わせている服や背景の場所は考えない。lounge=ジャージ・スウェット・レギンスなど運動用か部屋着の仕立て。"
              "casual=Tシャツ・デニムなど普段着。polished=えりやセンタープレスがあり生地にハリがある、通勤や食事に着られる服。"
              "dressy=パーティー・式に着る服"),
    Attr("skin", "肌の見え方", ("covered", "some", "revealing"), ("覆う", "少し", "見せる"), ordered=True,
         applies_to=("トップス", "ワンピース"), cap=0.5,
         hint="着方ではなく服の形で、上半身だけで判断する（脚は数えない）。covered=首元が詰まり長袖か七分袖。"
              "some=Vネック・半袖・ノースリーブ・透ける生地のどれか。revealing=肩・背中・おなかが出る形（オフショルダー・キャミソール・背中の開き・おへそが出る丈）。"
              "前を開けて着ているだけなら数えない"),
    Attr("retro", "古着っぽさ", ("basic", "retro"), ("ベーシック", "レトロ・古着調"), ordered=True, cap=0.5,
         hint="服のデザインだけで判断し、写真全体の色あせ・ざらつき・フィルム風の加工は数えない。"
              "retro=古い年代の形（大きなえり・肩パッド・ハイウエストのテーパード）、昔の柄（ペイズリー・小さな幾何学柄・ゴブラン織り）、"
              "色あせ加工のどれかがある。それ以外は basic"),
    Attr("fit", "ゆとり", ("tight", "regular", "loose"), ("ぴったり", "ふつう", "ゆったり"), ordered=True,
         per_category=True, cap=0.5,
         hint="サイズを上げて着ているかではなく服の作りで決め、手がかり欄に書いた手がかりから選ぶ。"
              "トップス・ニット・アウター：肩の縫い目の位置と身幅（肩線が二の腕まで落ちて身幅が広ければ loose、体の線が出れば tight）。"
              "ワンピース・スカート：裾の広がり（タイト=tight、Aライン・ストレート=regular、フレア・ティアード=loose）。"
              "パンツ：脚まわり（レギンス・スキニー=tight、ストレート=regular、ワイド=loose）。"
              "平置きで体との関係も形も分からなければ unknown"),
    Attr("length", "丈", ("short", "regular", "long"), ("短め", "ふつう", "長め"), ordered=True,
         per_category=True, cap=0.5,
         hint="その種類の服としての丈を体の目印で。トップス・ニット：おへそより上=short、腰=regular、お尻が隠れる=long。"
              "アウター：腰まで=short、お尻〜ひざ上=regular、ひざ下=long。"
              "ワンピース・スカート：ひざ上=short、ひざ〜ふくらはぎ=regular、それより下=long。"
              "パンツ：ショーツ=short、クロップド・アンクル=regular、フル丈=long。"
              "裾が写っていない、裾をインしているときは unknown"),
]

ATTR_BY_KEY = {a.key: a for a in ATTRS}


def label_of(key: str, value: str | None) -> str:
    a = ATTR_BY_KEY[key]
    if value in a.values:
        return a.labels[a.values.index(value)]
    return {UNKNOWN: "分からない", NA: "対象外"}.get(value or "", "分からない")


def finalize(category: str, attrs: dict[str, str]) -> dict[str, str]:
    """Gemini の答えを保存の形に直す：種類で数えない要素を NA に、知らない値を unknown に。"""
    out = {}
    for a in ATTRS:
        v = attrs.get(a.key, UNKNOWN)
        if not a.applies(category):
            v = NA
        elif v not in a.values:
            v = UNKNOWN
        out[a.key] = v
    return out
