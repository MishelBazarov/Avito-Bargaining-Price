"""Рассчитать макро-F1 Stepik на размеченных диалогах val"""

import argparse
import json
from pathlib import Path

from bargaining_price.data import read_dialogues, read_targets
from bargaining_price.metrics import score_predictions, write_predictions
from bargaining_price.model import PROJECT_DIR, add_prediction_options, predict_dialogues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_prediction_options(parser)
    parser.add_argument("--data", type=Path, default=PROJECT_DIR / "data" / "val.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "artifacts" / "validation")
    args = parser.parse_args()

    dialogues = read_dialogues(args.data)
    predictions = predict_dialogues(
        dialogues, args.base_model, args.adapter, args.device, args.precision, args.batch_size
    )
    # Эталоны читаются только после того, как все ответы получены.
    report = score_predictions(dialogues, read_targets(args.data), predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(args.output_dir / "predictions.csv", dialogues, predictions)
    report_text = json.dumps(report, ensure_ascii=False, indent=2)
    (args.output_dir / "metrics.json").write_text(report_text + "\n", encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
