import argparse
from pathlib import Path

import cv2


def find_first_image(directory: Path) -> Path:
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images = sorted(directory.glob(pattern))
        if images:
            return images[0]
    raise FileNotFoundError(f"画像が見つかりません: {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description="最初の画像をプレビューします")
    parser.add_argument("directory", nargs="?", default=".", help="画像フォルダー")
    args = parser.parse_args()

    image_dir = Path(args.directory)
    if not image_dir.is_absolute():
        image_dir = Path(__file__).resolve().parent.parent / image_dir

    image_path = find_first_image(image_dir)
    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"画像を読み込めませんでした: {image_path}")

    print("画像ファイル:", image_path.name)
    print("画像サイズ:", image.shape)

    cv2.imshow("Preview", image)
    print("ウィンドウを閉じるか、何かキーを押してください")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
