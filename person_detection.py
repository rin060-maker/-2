import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def find_first_image(directory: Path) -> Path:
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images = sorted(directory.glob(pattern))
        if images:
            return images[0]
    raise FileNotFoundError(f"画像が見つかりません: {directory}")


def load_model(model_name: str) -> YOLO:
    try:
        return YOLO(model_name)
    except Exception as first_error:
        if model_name != "yolo11n.pt":
            print(f"{model_name} を読み込めないため yolo11n.pt を試します")
            try:
                return YOLO("yolo11n.pt")
            except Exception:
                raise first_error
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOで画像内の人物を検出します")
    parser.add_argument("source", nargs="?", help="画像ファイルまたは画像フォルダー")
    parser.add_argument("--model", default="yolo26n.pt", help="YOLOモデル名")
    parser.add_argument("--confidence", type=float, default=0.25, help="検出の信頼度閾値")
    parser.add_argument("--output", default="detection_output", help="結果の保存先")
    parser.add_argument("--preview", action="store_true", help="検出結果をウィンドウ表示")
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parent
    if args.source:
        source = Path(args.source)
        if not source.is_absolute():
            source = workspace / source
    else:
        source = find_first_image(workspace)

    if not source.exists():
        raise FileNotFoundError(f"入力が見つかりません: {source}")

    model = load_model(args.model)
    results = model.predict(
        source=str(source),
        classes=[0],  # COCOデータセットの person クラス
        conf=args.confidence,
        save=True,
        project=str(workspace / args.output),
        name="persons",
    )

    print(f"入力: {source}")

    person_count = 0
    for image_index, result in enumerate(results, start=1):
        image_person_count = 0
        for box in result.boxes:
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            image_person_count += 1
            print(
                f"画像 {image_index}: 人物{x1,y1,x2,y2} "
                f"信頼度={confidence:.2f}"
            )

        person_count += image_person_count
        print(f"画像 {image_index}: 人物数={image_person_count}")

        if args.preview:
            cv2.imshow("Person Detection", result.plot())
            cv2.waitKey(0)

    cv2.destroyAllWindows()
    print(f"検出した人物の合計: {person_count}")


if __name__ == "__main__":
    main()
