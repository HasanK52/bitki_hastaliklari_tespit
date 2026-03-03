from rembg import remove
from PIL import Image
import numpy as np
import io

def remove_background(image_bytes):
    """
    Verilen resmin arka planını temizler ve sadece ön planı bırakır.
    """
    result = remove(image_bytes)
    img = Image.open(io.BytesIO(result)).convert("RGB")
    return np.array(img)
