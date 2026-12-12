"""Применить обученный FRED к test.csv и собрать answer.csv"""

import argparse
from pathlib import Path

from bargaining_price.data import read_dialogues
from bargaining_price.metrics import write_predictions
from bargaining_price.model import PROJECT_DIR, add_prediction_options, predict_dialogues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_prediction_options(parser)
    parser.add_argument("--data", type=Path, default=PROJECT_DIR / "data" / "test.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "answer.csv")
    args = parser.parse_args()
    source_paths = {args.data.resolve()}
    source_paths.update((PROJECT_DIR / "data" / name).resolve() for name in ("train.csv", "val.csv", "test.csv"))
    if args.output.resolve() in source_paths:
        parser.error("--output должен отличаться от исходных CSV.")

    dialogues = read_dialogues(args.data)
    predictions = predict_dialogues(
        dialogues, args.base_model, args.adapter, args.device, args.precision, args.batch_size
    )
    write_predictions(args.output, dialogues, predictions)
    print(f"Сохранено {len(predictions)} ответов в {args.output}.")


if __name__ == "__main__":
    main()
