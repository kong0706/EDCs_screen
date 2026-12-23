"""Generate OOF stacking with all candidate ML and GNN models.

This is the all-candidate version of run_oof_stacking_stratify.py:
20 ML models (4 algorithms x 5 representations) and 5 GNN models are
entered into the OOF matrix. The L1 LogisticRegressionCV meta-model then
selects a sparse subset using only outer-train OOF predictions.
"""

import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from joblib import Parallel, delayed, dump, load
from sklearn.base import clone
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from torch_geometric.loader import DataLoader
from torch_geometric.nn.models import AttentiveFP
from rdkit import Chem

from model import GATModel, GCNModel, GINModel, GraphTransformerModel
from utils import LoadDataset, mol_to_graph_data_obj_simple

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "datasets"
ML_ROOT = ROOT / "Baseline_ml"
GNN_ROOT = ROOT / "Baseline_gnn"
PARAM_ROOT = ROOT / "best_hyperparameters"
OUTPUT_ROOT = ROOT / "stacking"
SEED = 6
GNN_SEED = 0

# 用 outer-train 内部的二级 OOF 预测选择 stacking 的分类阈值。
# MCC 与当前基模型/元模型的选择目标一致，适合类别不平衡任务。
STACKING_THRESHOLD_METRIC = "MCC"
STACKING_THRESHOLD_GRID = np.linspace(0.01, 0.99, 991)

CONFIGS = [
    # Matches all 47 tasks in ./stacking
    ('5AR1', 'binder', 'none', 'none'),
    ('5AR2', 'binder', 'none', 'none'),
    ('AR', 'agonist', 'none', 'none'),
    ('AR', 'antagonist', 'none', 'none'),
    ('AR', 'binder', 'none', 'none'),
    ('AhR', 'agonist', 'none', 'none'),
    ('CAR', 'agonist', 'none', 'none'),
    ('CYP19', 'binder', 'none', 'none'),
    ('DIO1', 'binder', 'none', 'ros'),
    ('DIO2', 'binder', 'none', 'none'),
    ('DIO3', 'binder', 'none', 'none'),
    ('ERA', 'agonist', 'none', 'none'),
    ('ERA', 'antagonist', 'none', 'none'),
    ('ERA', 'binder', 'none', 'none'),
    ('ERB', 'agonist', 'none', 'none'),
    ('ERB', 'antagonist', 'none', 'none'),
    ('ERB', 'binder', 'none', 'none'),
    ('ERR', 'agonist', 'ros', 'ros'),
    ('ERR', 'antagonist', 'none', 'none'),
    ('ERR', 'binder', 'none', 'none'),
    ('FXR', 'agonist', 'none', 'none'),
    ('FXR', 'antagonist', 'none', 'none'),
    ('FXR', 'binder', 'none', 'none'),
    ('GR', 'agonist', 'none', 'none'),
    ('GR', 'antagonist', 'none', 'none'),
    ('GR', 'binder', 'none', 'none'),
    ('NIS', 'binder', 'ros', 'ros'),
    ('PPARA', 'agonist', 'none', 'none'),
    ('PPARA', 'binder', 'none', 'none'),
    ('PPARD', 'agonist', 'none', 'none'),
    ('PPARD', 'binder', 'none', 'none'),
    ('PPARG', 'agonist', 'none', 'none'),
    ('PPARG', 'antagonist', 'ros', 'ros'),
    ('PPARG', 'binder', 'none', 'none'),
    ('PR', 'agonist', 'none', 'none'),
    ('PR', 'antagonist', 'none', 'none'),
    ('PR', 'binder', 'none', 'none'),
    ('PXR', 'agonist', 'none', 'none'),
    ('PXR', 'binder', 'none', 'none'),
    ('RAR', 'agonist', 'ros', 'ros'),
    ('RAR', 'antagonist', 'none', 'none'),
    ('RXR', 'agonist', 'none', 'none'),
    ('RXR', 'binder', 'none', 'none'),
    ('TPO', 'binder', 'none', 'none'),
    ('TR', 'antagonist', 'none', 'none'),
    ('TSHR', 'agonist', 'none', 'none'),
    ('TSHR', 'antagonist', 'ros', 'ros'),
]

# 所有候选基础模型：4 个 ML 算法 × 5 种表示 = 20 个 ML，
# 再加 5 个 GNN。模型名称会作为 OOF 特征列名。
ML_ALGORITHMS = ("lgb", "RF", "SVM", "xgb")
ML_REPRESENTATIONS = ("descriptors", "maccs", "mol2vec", "morgan", "rdk")
ML_BASE = {
    f"{algorithm}-{rep}": (rep, algorithm)
    for algorithm in ML_ALGORITHMS
    for rep in ML_REPRESENTATIONS
}
GNN_BASE = ("GT", "GIN", "GCN", "GAT", "AFP")
ML_N_JOBS = int(os.environ.get("ML_OOF_N_JOBS", "4"))
SVM_LEARNERS = {learner for learner, (_, algorithm) in ML_BASE.items() if algorithm == "SVM"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def sample_indices(indices, labels, method):
    if method == "none":
        return np.asarray(indices, dtype=int)
    sampler = {"rus": RandomUnderSampler, "ros": RandomOverSampler}[method](random_state=42)
    x, _ = sampler.fit_resample(np.asarray(indices).reshape(-1, 1), labels[indices])
    return x.ravel().astype(int)


def metrics(y, score, threshold=0.5, hard_pred=None):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if hard_pred is None:
        pred = (score >= threshold).astype(int)
    else:
        pred = np.asarray(hard_pred, dtype=int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    precision, recall, _ = precision_recall_curve(y, score)
    return {
        "AUC": roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan,
        "PR-AUC": auc(recall, precision),
        "ACC": accuracy_score(y, pred),
        "BA": balanced_accuracy_score(y, pred),
        "SE": tp / (tp + fn) if tp + fn else 0.0,
        "SP": tn / (tn + fp) if tn + fp else 0.0,
        "F1": f1_score(y, pred, zero_division=0),
        "MCC": matthews_corrcoef(y, pred),
    }


def _threshold_metric_value(y_true, hard_pred, metric):
    """Return a threshold-dependent metric without using the outer test labels."""
    metric = metric.upper()
    if metric == "MCC":
        return matthews_corrcoef(y_true, hard_pred)
    if metric == "BA":
        return balanced_accuracy_score(y_true, hard_pred)
    if metric == "F1":
        return f1_score(y_true, hard_pred, zero_division=0)
    if metric == "ACC":
        return accuracy_score(y_true, hard_pred)
    if metric == "SE":
        cm = confusion_matrix(y_true, hard_pred, labels=[0, 1])
        _, _, fn, tp = cm.ravel()
        return tp / (tp + fn) if tp + fn else 0.0
    if metric == "SP":
        cm = confusion_matrix(y_true, hard_pred, labels=[0, 1])
        tn, fp, _, _ = cm.ravel()
        return tn / (tn + fp) if tn + fp else 0.0
    raise ValueError(
        f"Unsupported threshold metric: {metric}. "
        "Use one of MCC, BA, F1, ACC, SE, SP."
    )


def optimize_threshold(y_true, score, metric=STACKING_THRESHOLD_METRIC):
    """Choose a threshold using only second-level OOF predictions.

    The returned threshold is selected before the final meta model is fit on all
    outer-train OOF features, and is then applied unchanged to outer-test scores.
    """
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(y_true) != len(score):
        raise ValueError("y_true and score must have the same length")
    if not np.all(np.isfinite(score)):
        raise ValueError("score contains NaN or infinite values")
    if len(np.unique(y_true)) < 2:
        raise ValueError("Threshold optimization requires both classes")

    # 既保留固定网格，也加入实际预测值；由于 hard prediction 只会在
    # score 取值处发生变化，这样可以避免网格步长漏掉真正最优点。
    candidate_thresholds = np.unique(
        np.concatenate((STACKING_THRESHOLD_GRID, score, np.array([0.0, 1.0])))
    )

    best_threshold = 0.5
    best_value = -np.inf
    for threshold in candidate_thresholds:
        hard_pred = (score >= threshold).astype(int)
        value = _threshold_metric_value(y_true, hard_pred, metric)
        # Ties are resolved by choosing the threshold closest to 0.5.
        if (value > best_value + 1e-12 or
                (np.isclose(value, best_value, atol=1e-12) and
                 abs(threshold - 0.5) < abs(best_threshold - 0.5))):
            best_threshold = float(threshold)
            best_value = float(value)

    return best_threshold, best_value


def load_data(target, data_type):
    """Load all representations and graph data, repairing only an in-memory cache mismatch."""
    data_dir = DATA_ROOT / target / f"{data_type}_train"
    raw = pd.read_excel(data_dir / "raw" / f"{data_type}_train.xlsx")
    smiles = raw["standardized_smiles"].astype(str).to_numpy()
    labels = raw["Label"].astype(int).to_numpy()
    cached = LoadDataset(root=str(data_dir), raw_filename=f"{data_type}_train.xlsx")
    cached_smiles = np.asarray([str(cached[i].smiles) for i in range(len(cached))])
    if np.array_equal(smiles, cached_smiles):
        graph = [cached[i] for i in range(len(cached))]
    else:
        # Some old processed/ files do not match a newly regenerated raw Excel file.
        # Rebuild graph objects in memory; no project file is modified.
        print("graph cache 与 raw 数据顺序不一致，改用 raw 数据临时重建图...", flush=True)
        graph = []
        for smi, label in zip(smiles, labels):
            data = mol_to_graph_data_obj_simple(Chem.MolFromSmiles(smi))
            data.y = torch.tensor([label], dtype=torch.float32)
            graph.append(data)
    ml = {}
    for rep in {v[0] for v in ML_BASE.values()}:
        path = DATA_ROOT / target / f"{data_type}_train" / rep / f"{rep}.csv"
        df = pd.read_csv(path)
        if not np.array_equal(smiles, df.iloc[:, 0].astype(str).to_numpy()):
            raise ValueError(f"{rep} 与图数据的 SMILES 顺序不一致")
        if not np.array_equal(labels, df.iloc[:, -1].astype(int).to_numpy()):
            raise ValueError(f"{rep} 与图数据的标签顺序不一致")
        ml[rep] = df.iloc[:, 1:-1].to_numpy()
    return graph, ml, smiles, labels


def resolve_ml_template_dir(target, data_type, sampling):
    """Resolve ML models strictly under the user-defined ``ML_ROOT``.

    The script intentionally does not fall back to another model directory.
    ``ML_ROOT`` is the single source of truth for the ML artifacts used by the
    stacking experiment.  A task must contain the complete set of 20 candidate
    model files under the expected directory; otherwise the task fails loudly
    instead of silently mixing artifacts from different training pipelines.
    """
    candidate = ML_ROOT / target / data_type / sampling / "final_models" / "Replicate_1"
    required = [
        f"{algorithm}_{rep}.joblib"
        for algorithm in ML_ALGORITHMS
        for rep in ML_REPRESENTATIONS
    ]
    missing = [filename for filename in required if not (candidate / filename).exists()]
    if missing:
        raise FileNotFoundError(
            "ML_ROOT 中缺少完整的 20 个 ML 模型文件。\n"
            f"ML_ROOT: {ML_ROOT}\n"
            f"任务目录: {candidate}\n"
            "缺少文件:\n"
            + "\n".join(f"- {filename}" for filename in missing)
        )
    return candidate


def fit_ml(template_dir, rep, algorithm, x, y, fit_idx, sampling):
    """Clone the selected model; do not perform a new hyperparameter search."""
    template = load(template_dir / f"{algorithm}_{rep}.joblib")
    model = clone(template)
    sampled = sample_indices(fit_idx, y, sampling)
    model.fit(x[sampled], y[sampled])
    return model


def _fit_predict_ml(template_dir, rep, algorithm, x, y, fit_idx, val_idx, sampling):
    """供fold内并行用的顶层函数：训练一个ML基学习器并返回其在val_idx上的正类概率。"""
    model = fit_ml(template_dir, rep, algorithm, x, y, fit_idx, sampling)
    proba = model.predict_proba(x[val_idx])[:, 1]
    hard_pred = model.predict(x[val_idx]) if algorithm == "SVM" else None
    return proba, hard_pred


def make_gnn(name, params):
    kwargs = dict(
        in_channels=32,
        hidden_channels=params["hidden_channels"],
        out_channels=1,
        edge_dim=11,
        num_layers=params["num_layers"],
        dropout=params["dropout"],
    )
    if name == "GT":
        kwargs["n_heads"] = params["n_heads"]
        return GraphTransformerModel(**kwargs)
    if name == "GIN":
        return GINModel(**kwargs)
    if name == "GCN":
        return GCNModel(**kwargs)
    if name == "GAT":
        return GATModel(**kwargs)
    if name == "AFP":
        kwargs["num_timesteps"] = params["num_timesteps"]
        return AttentiveFP(**kwargs)
    raise ValueError(f"Unknown GNN model: {name}")

def gnn_forward(model, loader):
    out = []
    with torch.no_grad():
        model.eval()
        for batch in loader:
            batch = batch.to(DEVICE)
            z = model(batch.x.float(), batch.edge_index.long(), batch.edge_attr.float(), batch.batch.long())
            out.extend(torch.sigmoid(z).view(-1).cpu().numpy())
    return np.asarray(out)


def gnn_loss(model, loader, loss_fn):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            z = model(batch.x.float(), batch.edge_index.long(), batch.edge_attr.float(), batch.batch.long())
            total += loss_fn(z.view(-1), batch.y.float().view(-1)).item()
    return total / max(len(loader), 1)


def fit_gnn(name, params, graphs, labels, fit_idx, sampling, seed):
    """Train one GNN with an internal validation split; the OOF fold stays untouched."""
    set_seed(seed)
    # 与原始GNN脚本对齐：outer_train相当于temp_train(总量90%)，val要占总量10%，故相对比例为0.1/0.9
    val_relative = 0.1 / 0.9
    fit_idx, val_idx = train_test_split(np.asarray(fit_idx), test_size=val_relative, random_state=42,stratify=labels[fit_idx])
    train_idx = sample_indices(fit_idx, labels, sampling)
    train_loader = DataLoader([graphs[i] for i in train_idx], batch_size=params["batch_size"], shuffle=True)
    val_loader = DataLoader([graphs[i] for i in val_idx], batch_size=params["batch_size"], shuffle=False)

    model = make_gnn(name, params).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=params["gamma"])
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([params["pos_weight"]], dtype=torch.float32, device=DEVICE)
    )

    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(200):
        model.train()
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            z = model(batch.x.float(), batch.edge_index.long(), batch.edge_attr.float(), batch.batch.long())
            loss = loss_fn(z.view(-1), batch.y.float().view(-1))
            loss.backward()
            optimizer.step()
        scheduler.step()
        if (epoch + 1) % 5 == 0:
            val_loss = gnn_loss(model, val_loader, loss_fn)
            if val_loss < best_loss:
                best_loss, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
                if stale > 4:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model

def run_task(target, data_type, ml_sampling, gnn_sampling):
    task_out = OUTPUT_ROOT / target / data_type / f"ML_{ml_sampling}_GNN_{gnn_sampling}"
    task_out.mkdir(parents=True, exist_ok=True)
    print(f"\nTask: {target}/{data_type} | ML={ml_sampling}, GNN={gnn_sampling} | seed={SEED}")

    graphs, x_by_rep, smiles, y = load_data(target, data_type)
    all_idx = np.arange(len(y))
    outer_train, outer_test = train_test_split(all_idx, test_size=0.1, random_state=SEED, stratify=y)
    names = list(ML_BASE) + list(GNN_BASE)
    oof = np.full((len(outer_train), len(names)), np.nan)
    oof_hard = np.full((len(outer_train), len(names)), np.nan)
    fold_id = np.full(len(outer_train), -1, dtype=int)
    params = json.loads((PARAM_ROOT / f"{target}_best_hyperparameters.json").read_text())
    template_dir = resolve_ml_template_dir(target, data_type, ml_sampling)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr_pos, va_pos) in enumerate(skf.split(outer_train, y[outer_train]), start=1):
        fit_idx, val_idx = outer_train[tr_pos], outer_train[va_pos]
        print(f"OOF fold {fold}/5: train={len(fit_idx)}, holdout={len(val_idx)}", flush=True)
        fold_id[va_pos] = fold

        parallel_results = Parallel(n_jobs=min(ML_N_JOBS, len(ML_BASE), os.cpu_count() or len(ML_BASE)), backend="loky")(
            delayed(_fit_predict_ml)(template_dir, rep, algorithm, x_by_rep[rep], y, fit_idx, val_idx, ml_sampling)
            for learner, (rep, algorithm) in ML_BASE.items()
        )
        pred = [result[0] for result in parallel_results]
        for j, (learner, result) in enumerate(zip(ML_BASE, parallel_results)):
            if learner in SVM_LEARNERS:
                oof_hard[va_pos, j] = result[1]

        for name in GNN_BASE:
            p = params[f"{data_type}_{gnn_sampling}_{name}"]
            model = fit_gnn(name, p, graphs, y, fit_idx, gnn_sampling, GNN_SEED)
            pred.append(gnn_forward(model, DataLoader([graphs[i] for i in val_idx], batch_size=max(p["batch_size"], 256), shuffle=False)))
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        oof[va_pos] = np.column_stack(pred)

    print("Loading baseline learners for the outer test set...", flush=True)
    test_pred = []
    test_hard = np.full((len(outer_test), len(names)), np.nan)
    for j, (learner, (rep, algorithm)) in enumerate(ML_BASE.items()):
        ml_baseline_path = template_dir / f"{algorithm}_{rep}.joblib"
        model = load(ml_baseline_path)
        test_pred.append(model.predict_proba(x_by_rep[rep][outer_test])[:, 1])
        if learner in SVM_LEARNERS:
            test_hard[:, j] = model.predict(x_by_rep[rep][outer_test])
        dump(model, task_out / f"final_{learner}.joblib")

    gnn_model_dir = GNN_ROOT / target / data_type / gnn_sampling / "graph_models" / "Replicate_1"
    for name in GNN_BASE:
        p = params[f"{data_type}_{gnn_sampling}_{name}"]
        gnn_baseline_path = gnn_model_dir / f"{name}.pth"
        model = make_gnn(name, p).to(DEVICE)
        model.load_state_dict(torch.load(gnn_baseline_path, map_location=DEVICE))
        model.eval()
        test_pred.append(gnn_forward(model, DataLoader([graphs[i] for i in outer_test], batch_size=max(p["batch_size"], 256), shuffle=False)))
        torch.save(model.state_dict(), task_out / f"final_{name}.pth")
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    test_pred = np.column_stack(test_pred)
    meta = LogisticRegressionCV(
        scoring=make_scorer(matthews_corrcoef), cv=5, random_state=42,
        solver="liblinear", penalty="l1", class_weight="balanced",
        Cs=[0.001, 0.01, 0.1, 1.0], max_iter=1000,
    )

    # 第二层 OOF：先对元模型本身做交叉验证，避免直接使用
    # meta.fit(oof, y).predict_proba(oof) 这种训练内预测来选阈值。
    meta_oof = cross_val_predict(
        meta,
        oof,
        y[outer_train],
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    # 最终元模型仍然使用全部 outer-train 的 base OOF 特征训练，
    # 但阈值只由上面的二级 OOF 预测确定，之后固定应用到 outer test。
    meta.fit(oof, y[outer_train])
    dump(meta, task_out / "stacking_meta_model.joblib")
    meta_test = meta.predict_proba(test_pred)[:, 1]
    stacking_threshold, threshold_oof_value = optimize_threshold(
        y[outer_train],
        meta_oof,
        metric=STACKING_THRESHOLD_METRIC,
    )

    with (task_out / "stacking_threshold.json").open("w") as f:
        json.dump(
            {
                "metric": STACKING_THRESHOLD_METRIC,
                "threshold": stacking_threshold,
                "second_level_oof_metric": threshold_oof_value,
                "selection_split": "outer_train_second_level_oof",
                "applied_to": "outer_test",
            },
            f,
            indent=2,
        )

    oof_df = pd.DataFrame({"sample_id": outer_train, "smiles": smiles[outer_train], "label": y[outer_train], "fold": fold_id})
    test_df = pd.DataFrame({"sample_id": outer_test, "smiles": smiles[outer_test], "label": y[outer_test]})
    for j, name in enumerate(names):
        oof_df[name] = oof[:, j]
        test_df[name] = test_pred[:, j]
    oof_df["stacking_probability"] = meta_oof
    oof_df["stacking_prediction"] = (meta_oof >= stacking_threshold).astype(int)
    test_df["stacking_probability"] = meta_test
    test_df["stacking_prediction"] = (meta_test >= stacking_threshold).astype(int)
    oof_df.to_csv(task_out / "oof_predictions.csv", index=False)
    test_df.to_csv(task_out / "test_predictions.csv", index=False)

    rows = []
    for j, name in enumerate(names):
        oof_hard_pred = oof_hard[:, j] if name in SVM_LEARNERS else None
        test_hard_pred = test_hard[:, j] if name in SVM_LEARNERS else None
        rows += [{"split": "OOF", "model": name, **metrics(y[outer_train], oof[:, j], hard_pred=oof_hard_pred)},
                 {"split": "test", "model": name, **metrics(y[outer_test], test_pred[:, j], hard_pred=test_hard_pred)}]
    # 保留优化阈值结果，同时额外保存固定阈值 0.5 的测试集结果，
    # 便于比较“阈值优化前后”的变化。
    rows += [{
        "split": "OOF",
        "model": "Stacking",
        "threshold": stacking_threshold,
        **metrics(y[outer_train], meta_oof, threshold=stacking_threshold),
    }, {
        "split": "test",
        "model": "Stacking",
        "threshold": stacking_threshold,
        **metrics(y[outer_test], meta_test, threshold=stacking_threshold),
    }, {
        "split": "test",
        "model": "Stacking_0.5",
        "threshold": 0.5,
        **metrics(y[outer_test], meta_test, threshold=0.5),
    }]
    pd.DataFrame(rows).to_csv(task_out / "metrics.csv", index=False)
    coefficients = pd.DataFrame({"learner": names, "coefficient": meta.coef_[0]})
    coefficients.to_csv(task_out / "stacking_coefficients.csv", index=False)
    selected = coefficients[coefficients["coefficient"].abs() > 1e-12]
    print("Selected base models by L1 meta-model:")
    if selected.empty:
        print("  none (all coefficients are zero)")
    else:
        print(selected.to_string(index=False))
    print(
        f"Stacking threshold ({STACKING_THRESHOLD_METRIC}) = "
        f"{stacking_threshold:.3f}; "
        f"second-level OOF {STACKING_THRESHOLD_METRIC} = "
        f"{threshold_oof_value:.3f}"
    )
    print(f"Done. Results: {task_out}")
    print(pd.DataFrame(rows).query("split == 'test'").to_string(index=False))

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for config in CONFIGS:
        run_task(*config)


if __name__ == "__main__":
    main()
