import cv2
from pathlib import Path

# 画像フォルダ
IMAGE_DIR = Path("input_images")

# フォルダ内の最初の画像を取得
images = sorted(IMAGE_DIR.glob("*"))

if not images:
    print("画像が見つかりません！")
    exit()

image_path = images[0]

img = cv2.imread(str(image_path))

if img is None:
    print("画像を読み込めませんでした")
    exit()

print("画像ファイル:", image_path.name)
print("画像サイズ:", img.shape)

# 画像を表示
cv2.imshow("Preview", img)

print("何かキーを押すと終了します")
cv2.waitKey(0)
cv2.destroyAllWindows()

# tannn
 print "aaaaaa"