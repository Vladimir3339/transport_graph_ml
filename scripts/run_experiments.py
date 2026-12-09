"""Опыты на v3_neighbors. Победитель выбирается только по проверке."""

import json
import os
import subprocess

import joblib

from tgml.config import ROOT, load_dotenv, load_yaml, project_path
from tgml.dataset import read_rows
from tgml.train import TARGETS, split_role, train_models


def _code_sha():
    """Коммит, на котором шло обучение, и признак грязного дерева."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"sha": "unknown", "dirty": True}
    dirty = subprocess.call(["git", "diff", "--quiet"], cwd=ROOT) != 0
    return {"sha": sha, "dirty": dirty}


def _round_tree(value):
    if isinstance(value, dict):
        return {key: _round_tree(item) for key, item in value.items()}
    if isinstance(value, float):
        return round(value, 4)
    return value


def _mae(model, rows):
    """Средняя абсолютная ошибка по трём целям, округлённая до четырёх знаков."""
    pred = model.predict_rows(rows)
    scores = {}
    for name in TARGETS:
        true = [row[name] for row in rows]
        guess = pred[name]
        scores[name] = round(float(sum(abs(a - b) for a, b in zip(true, guess)) / len(true)), 4)
    return scores


def main():
    """Читает версию признаков из train.yaml, учит модели и пишет победителя в joblib."""
    load_dotenv()
    cfg = load_yaml("train.yaml")
    preprocess = cfg["preprocess"]
    rows_path = project_path("data/processed/matched.jsonl")
    if not rows_path.exists():
        raise SystemExit(f"Нет таблицы обучения: {rows_path}")
    rows = read_rows(rows_path)
    print(f"строк {len(rows)}, признаки {preprocess}", flush=True)
    (ROOT / "mlruns").mkdir(exist_ok=True)
    tracking = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
    result = train_models(rows, preprocess, tracking)
    model_path = ROOT / "models" / "street_params.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "name": result["winner_name"],
            "preprocess": result["preprocess"],
            "features": result["features"],
            "model": result["winner"],
            "run_id": result["run_id"],
        },
        model_path,
    )

    # Та же модель на проверке, но тег полос стёрт. Это не участвует в выборе победителя.
    val_rows = [row for row in rows if split_role(row["lon"], row["lat"]) == 1]
    hidden = []
    for row in val_rows:
        item = dict(row)
        item["lanes_tag"] = -1
        hidden.append(item)
    ablation = _mae(result["winner"], hidden)

    versions_path = ROOT / "experiments" / "data_versions.json"
    data_versions = {}
    if versions_path.exists():
        data_versions = json.loads(versions_path.read_text(encoding="utf-8")).get("versions", {})

    summary = _round_tree(
        {
            "code": _code_sha(),
            "preprocess": preprocess,
            "data_versions": {
                name: {"md5": item.get("md5"), "rows": item.get("rows")}
                for name, item in data_versions.items()
            },
            "counts": result["counts"],
            "winner": result["winner_name"],
            "run_id": result["run_id"],
            "run_ids": result["run_ids"],
            "val_mae": result["val_mae"],
            "test_mae": result["test_mae"],
            "val_mae_without_lanes_tag": ablation,
            "rule": result["rule"],
            "model_path": "models/street_params.joblib",
        }
    )
    dest = ROOT / "experiments" / "summary.json"
    dest.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"победитель {summary['winner']}  run {summary['run_id']}", flush=True)
    for name in summary["val_mae"]:
        scores = summary["val_mae"][name]
        lanes = scores["lanes"]
        p1 = scores["p1"]
        p2 = scores["p2"]
        print(f"{name:16} lanes {lanes:8}  p1 {p1:8}  p2 {p2:8}", flush=True)
    print(f"модель {model_path}", flush=True)


if __name__ == "__main__":
    main()
