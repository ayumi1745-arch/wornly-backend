"""アップロードされた画像を縮めて保存する。"""
import io

from fastapi import HTTPException, UploadFile
from PIL import Image as PILImage
from PIL import ImageOps
from sqlalchemy.orm import Session

from ..models import Image

MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 900


async def read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "画像は 10MB までです")
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(415, "画像ファイルを選んでください")
    return data


def to_jpeg(data: bytes) -> bytes:
    """向きを直し、長い辺を MAX_SIDE までに縮めて JPEG にする（Gemini に送る量と保存量を減らす）。"""
    try:
        img = ImageOps.exif_transpose(PILImage.open(io.BytesIO(data))).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(415, "画像を読み込めませんでした") from e
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=85)
    return out.getvalue()


def save_image(db: Session, jpeg: bytes, user_id: int | None) -> Image:
    image = Image(content_type="image/jpeg", data=jpeg, uploaded_by=user_id)
    db.add(image)
    db.commit()
    return image
