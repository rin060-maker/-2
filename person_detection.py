import argparse
from pathlib import Path

import cv2
import numpy as np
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


def find_heat_regions(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """サーマル画像の暖色（赤・橙・黄）領域を連結成分として抽出します。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # サーマル表示の暖色だけを抽出し、暗い領域や青紫の背景は除外します。
    warm_mask = cv2.inRange(hsv, np.array([0, 100, 150]), np.array([35, 255, 255]))
    warm_mask = cv2.morphologyEx(
        warm_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
    )
    warm_mask = cv2.morphologyEx(
        warm_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )

    # サーマルカメラの上部温度バーと下部ブランド表示は熱源とみなさない。
    height, width = warm_mask.shape
    warm_mask[: max(1, int(height * 0.12)), :] = 0
    warm_mask[int(height * 0.98) :, :] = 0

    contours, _ = cv2.findContours(warm_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    heat_regions: list[tuple[int, int, int, int]] = []
    image_area = image.shape[0] * image.shape[1]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(400, image_area * 0.001):
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if width < 8 or height < 8:
            continue
        heat_regions.append((x, y, x + width, y + height))

    # 重なりの大きい枠を統合します。
    merged: list[list[int]] = []
    for x1, y1, x2, y2 in sorted(heat_regions, key=lambda box: box[0]):
        for box in merged:
            if x1 <= box[2] and x2 >= box[0] and y1 <= box[3] and y2 >= box[1]:
                box[0] = min(box[0], x1)
                box[1] = min(box[1], y1)
                box[2] = max(box[2], x2)
                box[3] = max(box[3], y2)
                break
        else:
            merged.append([x1, y1, x2, y2])

    return [(box[0], box[1], box[2], box[3]) for box in merged]


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOで人物とサーマル画像の熱源を検出します")
    parser.add_argument("source", nargs="?", help="画像ファイルまたは画像フォルダー")
    parser.add_argument("--model", default="yolo26n.pt", help="YOLOモデル名")
    parser.add_argument("--confidence", type=float, default=0.25, help="人物検出の信頼度閾値")
    parser.add_argument("--output", default="detection_output", help="結果の保存先")
    parser.add_argument("--name", default="persons_and_heat", help="保存フォルダー名")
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
        classes=[0],
        conf=args.confidence,
        save=False,
    )

    output_dir = workspace / args.output / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"入力: {source}")

    person_count = 0
    heat_count = 0
    for image_index, result in enumerate(results, start=1):
        person_image_count = 0
        for box in result.boxes:
            person_image_count += 1
        person_count += person_image_count

        plotted = result.plot()
        heat_regions = find_heat_regions(plotted)
        heat_count += len(heat_regions)

        for x1, y1, x2, y2 in heat_regions:
            cv2.rectangle(plotted, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(
                plotted,
                "heat source",
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        print(f"画像 {image_index}: 人物数={person_image_count}, 熱源数={len(heat_regions)}")

        source_name = Path(result.path).name
        output_path = output_dir / source_name
        cv2.imwrite(str(output_path), plotted)

        if args.preview:
            cv2.imshow("Person and Heat Detection", plotted)
            cv2.waitKey(0)

    cv2.destroyAllWindows()
    print(f"検出した人物の合計: {person_count}")
    print(f"検出した熱源の合計: {heat_count}")
    print(f"保存先: {output_dir}")


if __name__ == "__main__":
    main()
