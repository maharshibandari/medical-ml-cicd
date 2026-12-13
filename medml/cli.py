"""Command line: report, train, predict, serve.

    python -m medml.cli report
    python -m medml.cli train --out model.json
    python -m medml.cli predict --model model.json --row data/one_row.json
    python -m medml.cli serve --model model.json --port 8000
"""

import argparse
import json
import sys

from . import report as report_mod
from .data import FEATURES
from .model import LogisticRegression


def _print_report(result):
    print("medical-ml-cicd - held-out evaluation")
    print(f"rows {result['rows']}  train {result['train_rows']}  test {result['test_rows']}  "
          f"malignant {result['malignant_total']}  threshold {result['threshold']}")
    print()
    print(f"  accuracy   {result['accuracy']:.3f}")
    print(f"  precision  {result['precision']:.3f}")
    print(f"  recall     {result['recall']:.3f}")
    print(f"  f1         {result['f1']:.3f}")
    print(f"  roc auc    {result['roc_auc']:.3f}")
    print()
    print(f"  confusion on the test set: tp {result['tp']}  fp {result['fp']}  "
          f"tn {result['tn']}  fn {result['fn']}")
    print()
    print("reproduce: python -m medml.cli report")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="medml", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_report = sub.add_parser("report", help="train, evaluate and print the numbers")
    p_report.add_argument("--json", action="store_true", help="print the numbers as JSON")
    p_report.add_argument("--seed", type=int, default=42)
    p_report.add_argument("--test-fraction", type=float, default=0.2)
    p_report.add_argument("--epochs", type=int, default=400)

    p_train = sub.add_parser("train", help="train and save a model")
    p_train.add_argument("--out", default="model.json")

    p_predict = sub.add_parser("predict", help="score one row from a JSON file")
    p_predict.add_argument("--model", required=True)
    p_predict.add_argument("--row", required=True, help="JSON file: {\"features\": [30 numbers]}")

    p_serve = sub.add_parser("serve", help="run the inference API")
    p_serve.add_argument("--model", required=True)
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--threshold", type=float, default=0.5)

    args = parser.parse_args(argv)

    if args.command == "report":
        result = report_mod.run(seed=args.seed, test_fraction=args.test_fraction,
                                epochs=args.epochs)
        if args.json:
            payload = {k: v for k, v in result.items() if k != "model"}
            print(json.dumps(payload, indent=2))
        else:
            _print_report(result)
        return 0

    if args.command == "train":
        result = report_mod.run()
        result["model"].save(args.out)
        print(f"saved {args.out}  (test accuracy {result['accuracy']:.3f}, "
              f"auc {result['roc_auc']:.3f})")
        return 0

    if args.command == "predict":
        with open(args.row) as fh:
            payload = json.load(fh)
        features = payload.get("features")
        if not isinstance(features, list) or len(features) != len(FEATURES):
            print(f"error: features must be a list of {len(FEATURES)} numbers", file=sys.stderr)
            return 2
        model = LogisticRegression.load(args.model)
        probability = model.predict_proba([[float(v) for v in features]])[0]
        print(json.dumps({"probability": round(probability, 4),
                          "label": 1 if probability >= 0.5 else 0}, indent=2))
        return 0

    if args.command == "serve":
        from .api import serve
        model = LogisticRegression.load(args.model)
        httpd = serve(model, port=args.port, threshold=args.threshold)
        print(f"serving on http://127.0.0.1:{args.port}  (GET /health, POST /predict)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
