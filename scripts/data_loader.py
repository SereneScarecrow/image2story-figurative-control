import tarfile
from pathlib import Path

ARCHIVE = "C:/Users/user/Downloads/val_images.json.gz"
OUT_DIR = Path("C:/Users/user/PROJECTS/repos/image2story-figurative-control/data/temp")
START = 11000   # с какого изображения начать (0-based)
END = 13000     # по какое (не включая)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif")

OUT_DIR.mkdir(parents=True, exist_ok=True)

count = 0   # сколько изображений прошло фильтр (индекс)
saved = 0
with tarfile.open(ARCHIVE, "r:gz") as tar:
    for member in tar:
        if not member.isfile():
            continue
        if not member.name.lower().endswith(IMAGE_EXTS):
            continue

        # пропустить всё до START
        if count < START:
            count += 1
            continue

        if count >= END:
            break

        f = tar.extractfile(member)
        if f is None:
            count += 1
            continue

        dest = OUT_DIR / Path(member.name).name
        dest.write_bytes(f.read())
        saved += 1
        count += 1

        if saved % 100 == 0:
            print(f"Сохранено {saved} (индекс {count - 1})")

print(f"Готово: {saved} изображений в {OUT_DIR}")