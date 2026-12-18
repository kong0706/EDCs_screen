import streamlit as st
st.set_page_config(page_title="Endo-Screen | EDCs Virtual Screening", layout="wide")

import json
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import load
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Draw, MACCSkeys
from streamlit_ketcher import st_ketcher
from torch_geometric.loader import DataLoader
from torch_geometric.nn.models import AttentiveFP

import deepchem as dc

from model import GraphTransformerModel, GINModel, GCNModel, GATModel
from utils import mol_to_graph_data_obj_simple

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRETRAIN_MOL2VEC_PATH = ROOT / "model_300dim.pkl"
HYPERPARAMS_DIR = ROOT / "best_hyperparameters"
STACKING_ROOT = ROOT / "stacking"
DATA_ROOT = ROOT / "datasets"
AD_ROOT = ROOT / "applicability_domain"

# All 25 base learners used by run_stacking.py (20 ML + 5 GNN).
# The meta-model input order is read from stacking_coefficients.csv at prediction time.
OOF_ML_BASE = {
    "lgb-descriptors": ("descriptors", "lgb"),
    "lgb-maccs": ("maccs", "lgb"),
    "lgb-mol2vec": ("mol2vec", "lgb"),
    "lgb-morgan": ("morgan", "lgb"),
    "lgb-rdk": ("rdk", "lgb"),
    "RF-descriptors": ("descriptors", "RF"),
    "RF-maccs": ("maccs", "RF"),
    "RF-mol2vec": ("mol2vec", "RF"),
    "RF-morgan": ("morgan", "RF"),
    "RF-rdk": ("rdk", "RF"),
    "SVM-descriptors": ("descriptors", "SVM"),
    "SVM-maccs": ("maccs", "SVM"),
    "SVM-mol2vec": ("mol2vec", "SVM"),
    "SVM-morgan": ("morgan", "SVM"),
    "SVM-rdk": ("rdk", "SVM"),
    "xgb-descriptors": ("descriptors", "xgb"),
    "xgb-maccs": ("maccs", "xgb"),
    "xgb-mol2vec": ("mol2vec", "xgb"),
    "xgb-morgan": ("morgan", "xgb"),
    "xgb-rdk": ("rdk", "xgb"),
}
OOF_GNN_BASE = ("GT", "GIN", "GCN", "GAT", "AFP")

# Must stay in sync with the 47 tasks in the stacking/ directory (CONFIGS in run_stacking.py).
OOF_CONFIGS = {
    (target, mode): (ml_sampling, gnn_sampling)
    for target, mode, ml_sampling, gnn_sampling in [
        ("5AR1", "binder", "none", "none"),
        ("5AR2", "binder", "none", "none"),
        ("AR", "agonist", "none", "none"),
        ("AR", "antagonist", "none", "none"),
        ("AR", "binder", "none", "none"),
        ("AhR", "agonist", "none", "none"),
        ("CAR", "agonist", "none", "none"),
        ("CYP19", "binder", "none", "none"),
        ("DIO1", "binder", "none", "ros"),
        ("DIO2", "binder", "none", "none"),
        ("DIO3", "binder", "none", "none"),
        ("ERA", "agonist", "none", "none"),
        ("ERA", "antagonist", "none", "none"),
        ("ERA", "binder", "none", "none"),
        ("ERB", "agonist", "none", "none"),
        ("ERB", "antagonist", "none", "none"),
        ("ERB", "binder", "none", "none"),
        ("ERR", "agonist", "ros", "ros"),
        ("ERR", "antagonist", "none", "none"),
        ("ERR", "binder", "none", "none"),
        ("FXR", "agonist", "none", "none"),
        ("FXR", "antagonist", "none", "none"),
        ("FXR", "binder", "none", "none"),
        ("GR", "agonist", "none", "none"),
        ("GR", "antagonist", "none", "none"),
        ("GR", "binder", "none", "none"),
        ("NIS", "binder", "ros", "ros"),
        ("PPARA", "agonist", "none", "none"),
        ("PPARA", "binder", "none", "none"),
        ("PPARD", "agonist", "none", "none"),
        ("PPARD", "binder", "none", "none"),
        ("PPARG", "agonist", "none", "none"),
        ("PPARG", "antagonist", "ros", "ros"),
        ("PPARG", "binder", "none", "none"),
        ("PR", "agonist", "none", "none"),
        ("PR", "antagonist", "none", "none"),
        ("PR", "binder", "none", "none"),
        ("PXR", "agonist", "none", "none"),
        ("PXR", "binder", "none", "none"),
        ("RAR", "agonist", "ros", "ros"),
        ("RAR", "antagonist", "none", "none"),
        ("RXR", "agonist", "none", "none"),
        ("RXR", "binder", "none", "none"),
        ("TPO", "binder", "none", "none"),
        ("TR", "antagonist", "none", "none"),
        ("TSHR", "agonist", "none", "none"),
        ("TSHR", "antagonist", "ros", "ros"),
    ]
}

TARGET_FULL_NAMES = {
    "5AR1": "5α-Reductase 1", "5AR2": "5α-Reductase 2",
    "AR": "Androgen Receptor", "CYP19": "Aromatase",
    "DIO1": "Type I Iodothyronine Deiodinase", "DIO2": "Type II Iodothyronine Deiodinase",
    "DIO3": "Type III Iodothyronine Deiodinase", "ERA": "Estrogen Receptor Alpha",
    "ERB": "Estrogen Receptor Beta", "FXR": "Farnesoid X Receptor",
    "GR": "Glucocorticoid Receptor", "NIS": "Sodium-Iodide Symporter",
    "PPARA": "PPAR Alpha", "PPARD": "PPAR Delta", "PPARG": "PPAR Gamma",
    "PR": "Progesterone Receptor", "PXR": "Pregnane X Receptor",
    "RXR": "Retinoid X Receptor", "TPO": "Thyroid Peroxidase",
    "TR": "Thyroid Hormone Receptor", "TSHR": "Thyroid-Stimulating Hormone Receptor",
    "AhR": "Aryl Hydrocarbon Receptor", "RAR": "Retinoic Acid Receptor",
    "CAR": "Constitutive Androstane Receptor", "ERR": "Estrogen-Related Receptor"
}

AD_CACHE = {}
_GNN_MODEL_CACHE = {}
_DESCRIPTOR_COLUMNS_CACHE = {}


def _task_dir(target, mode):
    """Return the artifact directory generated by run_stacking.py."""
    ml_sampling, gnn_sampling = OOF_CONFIGS[(target, mode)]
    return STACKING_ROOT / target / mode / f"ML_{ml_sampling}_GNN_{gnn_sampling}"


@st.cache_data
def load_stacking_thresholds():
    """Load per-target/mode OOF thresholds for display in the Tutorial.

    These thresholds are generated by run_stacking.py. They are
    currently informational only: online classification in run_prediction()
    still uses the fixed 0.5 threshold.
    """
    thresholds = {}
    for target, mode in sorted(OOF_CONFIGS):
        threshold_path = _task_dir(target, mode) / "stacking_threshold.json"
        if not threshold_path.exists():
            thresholds[(target, mode)] = None
            continue
        try:
            payload = json.loads(threshold_path.read_text())
            thresholds[(target, mode)] = float(payload["threshold"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            thresholds[(target, mode)] = None
    return thresholds


def _descriptor_columns(target, mode):
    """Read the descriptor column order used during training.

    Some datasets were generated with an older RDKit version and contain 208
    descriptors instead of the current Descriptors.descList length (210). Using
    the CSV column names prevents an inference-time feature-count/order mismatch.
    """
    key = (target, mode)
    if key not in _DESCRIPTOR_COLUMNS_CACHE:
        path = DATA_ROOT / target / f"{mode}_train" / "descriptors" / "descriptors.csv"
        if path.exists():
            _DESCRIPTOR_COLUMNS_CACHE[key] = pd.read_csv(path, nrows=0).columns[1:-1].tolist()
        else:
            _DESCRIPTOR_COLUMNS_CACHE[key] = [name for name, _ in Descriptors.descList]
    return _DESCRIPTOR_COLUMNS_CACHE[key]


def calc_features(smiles_list, tag, target, mode):
    """Build exactly the feature representation expected by the OOF models."""
    tag = tag.lower()
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    if any(mol is None for mol in mols):
        raise ValueError("Cannot calculate features for an invalid SMILES")

    if "desc" in tag:
        descriptor_funcs = dict(Descriptors.descList)
        columns = _descriptor_columns(target, mode)
        return np.asarray([[descriptor_funcs[name](mol) for name in columns] for mol in mols], dtype=float)
    if "maccs" in tag:
        return np.asarray([list(MACCSkeys.GenMACCSKeys(mol)) for mol in mols])
    if "rdk" in tag:
        return np.asarray([list(Chem.RDKFingerprint(mol)) for mol in mols])
    if "morgan" in tag:
        return np.asarray([list(AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)) for mol in mols])
    if "mol2vec" in tag:
        featurizer = dc.feat.Mol2VecFingerprint(pretrain_model_path=str(PRETRAIN_MOL2VEC_PATH))
        return np.asarray([featurizer.featurize(smi)[0].tolist() for smi in smiles_list])
    raise ValueError(f"Unsupported feature representation: {tag}")


def _load_gnn_model(model_name, target, mode, gnn_sampling):
    key = (target, mode, gnn_sampling, model_name)
    if key in _GNN_MODEL_CACHE:
        return _GNN_MODEL_CACHE[key]

    params_path = HYPERPARAMS_DIR / f"{target}_best_hyperparameters.json"
    params = json.loads(params_path.read_text())
    p = params[f"{mode}_{gnn_sampling}_{model_name}"]
    kwargs = {
        "in_channels": 32,
        "hidden_channels": p["hidden_channels"],
        "out_channels": 1,
        "edge_dim": 11,
        "num_layers": p["num_layers"],
        "dropout": p["dropout"],
    }
    if model_name == "GT":
        model = GraphTransformerModel(**kwargs, n_heads=p["n_heads"])
    elif model_name == "GIN":
        model = GINModel(**kwargs)
    elif model_name == "GCN":
        model = GCNModel(**kwargs)
    elif model_name == "GAT":
        model = GATModel(**kwargs)
    elif model_name == "AFP":
        model = AttentiveFP(**kwargs, num_timesteps=p["num_timesteps"])
    else:
        raise ValueError(f"Unsupported GNN model: {model_name}")
    checkpoint = _task_dir(target, mode) / f"final_{model_name}.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(f"OOF GNN model not found: {checkpoint}")
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.to(DEVICE).eval()
    _GNN_MODEL_CACHE[key] = model
    return model

def _load_oof_model(path):
    # Do not keep every task's large SVM/LightGBM objects in a process-wide
    # cache: Run All Targets would otherwise retain dozens of 20–30 MB models.
    if not path.exists():
        raise FileNotFoundError(f"Stratified OOF model not found: {path}")
    return load(path)


def run_prediction(target, mode, smiles_list):
    """Predict with all 25 base learners and the stacking meta-model."""
    if (target, mode) not in OOF_CONFIGS:
        st.error(f"No OOF stacking config for {target}-{mode}")
        return None, None

    valid_indices = []
    clean_smiles = []
    for index, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is not None:
            valid_indices.append(index)
            clean_smiles.append(Chem.MolToSmiles(mol, isomericSmiles=False))

    if not valid_indices:
        st.error("No valid SMILES found.")
        return None, None

    _, gnn_sampling = OOF_CONFIGS[(target, mode)]
    task_dir = _task_dir(target, mode)
    meta_path = task_dir / "stacking_meta_model.joblib"
    meta_model = _load_oof_model(meta_path)
    # 暂按固定 0.5 阈值输出类别；stacking_threshold.json 暂不用于线上判定。
    stacking_threshold = 0.5

    # Meta-model input order matches stacking_coefficients.csv (fallback: fixed order).
    coeff_path = task_dir / "stacking_coefficients.csv"
    if coeff_path.exists():
        learner_order = pd.read_csv(coeff_path)["learner"].astype(str).tolist()
    else:
        learner_order = list(OOF_ML_BASE) + list(OOF_GNN_BASE)
    unknown = [name for name in learner_order if name not in OOF_ML_BASE and name not in OOF_GNN_BASE]
    if unknown:
        raise ValueError(f"Unknown base learners in coefficients: {unknown}")

    feature_cache = {}
    probability_by_learner = {}
    for learner_name in learner_order:
        if learner_name not in OOF_ML_BASE:
            continue
        representation, _algorithm = OOF_ML_BASE[learner_name]
        if representation not in feature_cache:
            feature_cache[representation] = calc_features(clean_smiles, representation, target, mode)
        model = _load_oof_model(task_dir / f"final_{learner_name}.joblib")
        probability_by_learner[learner_name] = model.predict_proba(feature_cache[representation])[:, 1]

    gnn_learners = [name for name in learner_order if name in OOF_GNN_BASE]
    if gnn_learners:
        graphs = [mol_to_graph_data_obj_simple(Chem.MolFromSmiles(smi)) for smi in clean_smiles]
        params = json.loads((HYPERPARAMS_DIR / f"{target}_best_hyperparameters.json").read_text())
        for model_name in gnn_learners:
            p = params[f"{mode}_{gnn_sampling}_{model_name}"]
            model = _load_gnn_model(model_name, target, mode, gnn_sampling)
            loader = DataLoader(graphs, batch_size=max(int(p.get("batch_size", 64)), 256), shuffle=False)
            gnn_predictions = []
            with torch.no_grad():
                for batch in loader:
                    batch = batch.to(DEVICE)
                    logits = model(batch.x.float(), batch.edge_index.long(), batch.edge_attr.float(), batch.batch.long())
                    gnn_predictions.extend(torch.sigmoid(logits).view(-1).cpu().numpy())
            probability_by_learner[model_name] = np.asarray(gnn_predictions)

    meta_input = np.column_stack([np.asarray(probability_by_learner[name], dtype=float) for name in learner_order])
    expected_features = getattr(meta_model, "n_features_in_", meta_input.shape[1])
    if meta_input.shape[1] != expected_features:
        raise ValueError(
            "Meta-model input feature count mismatch: "
            f"expected {expected_features}, got {meta_input.shape[1]}"
        )

    valid_probabilities = meta_model.predict_proba(meta_input)[:, 1]
    probabilities = np.full(len(smiles_list), np.nan, dtype=float)
    probabilities[valid_indices] = valid_probabilities
    predictions = np.full(len(smiles_list), -1, dtype=int)
    predictions[valid_indices] = (valid_probabilities >= stacking_threshold).astype(int)
    return predictions, probabilities

# ── Applicability Domain ──
@st.cache_data
def load_threshold():
    path = AD_ROOT / "similarity_threshold.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {(r['receptor'], r['train_type']): r['p95_similarity'] for _, r in df.iterrows()}

threshold_dict = load_threshold()


def smiles_to_fp(smiles_list, nBits=2048):
    fps, valid = [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol:
            arr = np.zeros(nBits, dtype=np.int8)
            for bit in AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=nBits).GetOnBits():
                arr[bit] = 1
            fps.append(arr); valid.append(i)
    return np.asarray(fps, dtype=np.int8).reshape((-1, nBits)), valid


def calculate_ad(test_fps, train_fps, threshold, k=5, chunk_size=100):
    # 预计算训练集：float32 节省内存，train_sum 只算一次
    train_fps_f = train_fps.astype(np.float32)
    train_sum = train_fps_f.sum(1)  # (n_train,)

    results = {}
    n_test = test_fps.shape[0]

    for chunk_start in range(0, n_test, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_test)
        chunk = test_fps[chunk_start:chunk_end].astype(np.float32)

        # inter / union 形状均为 (chunk_size, n_train)，远小于原始 (n_test, n_train)
        inter = chunk @ train_fps_f.T
        union = chunk.sum(1)[:, None] + train_sum[None, :] - inter
        sims = np.nan_to_num(inter / union, nan=0.0)
        del inter, union

        for i_local in range(chunk.shape[0]):
            global_idx = chunk_start + i_local
            row = sims[i_local]
            top_k = np.partition(row, -k)[-k:] if len(row) >= k else row
            results[global_idx] = 'Inside AD' if top_k.mean() >= threshold else 'Outside AD'

        del chunk, sims

    return results


def load_train_fps(receptor, train_type):
    key = (receptor, train_type)
    if key in AD_CACHE: return AD_CACHE[key]
    base = DATA_ROOT / receptor / train_type / "morgan"
    npz_path = base / "morgan.npz"
    csv_path = base / "morgan.csv"
    if npz_path.exists():
        with np.load(npz_path) as data:
            packed = data["packed"]
        fps = np.unpackbits(packed, axis=1).astype(np.int8)
    elif csv_path.exists():
        fps = pd.read_csv(csv_path).iloc[:, 1:-1].values.astype(np.int8)
    else:
        raise FileNotFoundError(f"Applicability-domain training fingerprints not found: {npz_path} or {csv_path}")
    AD_CACHE[key] = fps
    return fps


def run_ad(smiles_list, receptor, mode):
    train_type = f"{mode}_train"
    threshold = threshold_dict.get((receptor, train_type))
    if threshold is None: return ["-"] * len(smiles_list)

    test_fps, valid_idx = smiles_to_fp(smiles_list)
    if not valid_idx:
        return ["Invalid SMILES"] * len(smiles_list)
    train_fps = load_train_fps(receptor, train_type)
    ad_raw = calculate_ad(test_fps, train_fps, threshold)
    idx_map = {orig: i for i, orig in enumerate(valid_idx)}

    results = []
    for i in range(len(smiles_list)):
        results.append(ad_raw[idx_map[i]] if i in idx_map else "Invalid SMILES")
    return results


# ── Streamlit UI ──
def main():
    st.markdown("<h1 style='text-align: center;'>内分泌干扰物（EDCs）虚拟筛选平台</h1>", unsafe_allow_html=True)
    schematic_path = ROOT / "Schematic diagram.png"
    if schematic_path.exists():
        st.image(str(schematic_path), caption="Schematic Diagram", use_column_width=True)

    # 初始化 session_state，用于在页面刷新后保留结果
    if "single_results" not in st.session_state:
        st.session_state.single_results = None
    if "all_results" not in st.session_state:
        st.session_state.all_results = None

    ALL_TASKS = sorted(OOF_CONFIGS.keys())

    st.sidebar.header("Target Configuration")
    all_targets = sorted(set(k[0] for k in ALL_TASKS))
    target_display = {f"{t}—{TARGET_FULL_NAMES.get(t, '')}": t for t in all_targets}
    selected_display = st.sidebar.selectbox("Select Receptor", list(target_display.keys()))
    selected_target = target_display[selected_display]
    available_modes = sorted(set(k[1] for k in ALL_TASKS if k[0] == selected_target))
    selected_mode = st.sidebar.selectbox("Select Mode", available_modes)

    # ── Tutorial ──
    with st.sidebar.expander("📖 Tutorial"):
        st.markdown("""欢迎来到内分泌干扰物虚拟筛选平台！

**1. 平台概述**

该平台预测小分子在不同效应（结合剂、激动剂、拮抗剂）下对内分泌系统关键靶标的活性，涵盖核受体、甲状腺激素代谢酶、类固醇合成酶及转运体，适用于内分泌干扰物（EDCs）的虚拟筛选与风险评估。每个任务使用 20 个 ML 基模型 + 5 个 GNN 基模型共 25 个基模型与 L1 元模型进行 stacking 集成预测（共 47 个任务）。

**2. 使用说明**

**第一步：选择你的靶标。** 先选择你想要预测的内分泌靶标，然后选择效应类型：结合剂、激动剂或拮抗剂。

**第二步：输入你的分子。** 有三种输入可供选择，选择一种输入方法：
- **Draw Molecule：** 使用化学结构编辑器绘制分子，绘制结束后需点击Apply，编辑器下方会显示SMILES。
- **SMILES String：** 直接粘贴分子的SMILES。
- **Batch Excel Upload：** 上传带有SMILES列的Excel文件批量预测（如有其他列，也会被保留）。

**第三步：开始你的预测。**
- **Start Calculation：** 仅预测所选的靶标和效应类型。
- **Run all Targets：** 预测所有的靶标和效应类型。

**第四步：解读输出结果。**

输出结果包括SMILES、Probability、Outcome、Applicability Domain，分别表示输入分子、预测概率、结果和适用域。预测概率在0-1之间，值越接近1，表明更可能表现出效应。当前暂按固定阈值0.5进行判定，概率≥0.5输出为Active，否则输出为Inactive。适用域包括Inside AD和Outside AD，Inside AD表明分子与训练数据较相似，预测结果可靠，Outside AD则相反。

**第五步：下载输出结果。**

在"Run all Targets"之后，您可以使用底部的"Download Results"按钮将所有预测下载为Excel文件。""")

        st.markdown("**6. 各靶标/效应的 OOF 阈值查询**")
        st.markdown(
            "<p style='color: #000000;'>阈值就是判断分子是否 Active 的概率界线：概率达到该值可判为 Active，低于该值可判为 Inactive；目前线上预测仍统一使用 0.5。</p>",
            unsafe_allow_html=True,
        )
        stacking_thresholds = load_stacking_thresholds()
        threshold_rows = []
        for target, mode in sorted(OOF_CONFIGS):
            threshold = stacking_thresholds.get((target, mode))
            threshold_rows.append({
                "Target": target,
                "Mode": mode,
                "OOF threshold": "—" if threshold is None else f"{threshold:.4f}",
            })
        st.dataframe(
            pd.DataFrame(threshold_rows),
            hide_index=True,
            use_container_width=True,
        )

    input_type = st.radio("Input Method", ["Draw Molecule", "SMILES String", "Batch Excel Upload"])
    smiles_list = []
    original_df = None  # 保存上传的原始 DataFrame，用于结果合并

    if input_type == "Draw Molecule":
        drawn = st_ketcher("")
        if drawn:
            st.write(f"Generated SMILES: {drawn}")
            smiles_list = [drawn]
    elif input_type == "SMILES String":
        s = st.text_input("Enter SMILES")
        if s: smiles_list = [s.strip()]
    else:
        file = st.file_uploader("Upload Excel file (must contain a 'SMILES' column)", type=["xlsx"])
        # Example Excel download (optional in a deployment package).
        example_path = ROOT / "example.xlsx"
        if example_path.exists():
            st.download_button(
                "📥 Download Example File", example_path.read_bytes(),
                file_name="example.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                help="Download an example Excel file to see the required format."
            )
        if file is not None:
            original_df = pd.read_excel(file, engine='openpyxl')
            if "SMILES" in original_df.columns:
                smiles_list = original_df["SMILES"].dropna().tolist()

    btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1])
    with btn_col2:
        start_single = st.button("Start Calculation", use_container_width=True)
        start_all = st.button("Run All Targets", use_container_width=True)

    # Single task
    if start_single and smiles_list:
        with st.spinner("Calculating..."):
            preds, probs = run_prediction(selected_target, selected_mode, smiles_list)
            ad_results = run_ad(smiles_list, selected_target, selected_mode)
            if preds is not None:
                res_df = pd.DataFrame({
                    "SMILES": smiles_list,
                    "Probability": [f"{p:.4f}" for p in probs],
                    "Outcome": [
                        "Active" if p == 1 else "Inactive" if p == 0 else "Invalid SMILES"
                        for p in preds
                    ],
                    "Applicability Domain": ad_results,
                })

                if original_df is not None:
                    res_df = original_df.merge(res_df, on="SMILES", how="left")

                st.session_state.single_results = res_df


    if st.session_state.single_results is not None:
        st.subheader("Results Table")
        st.dataframe(st.session_state.single_results)
        if len(smiles_list) == 1:
            mol = Chem.MolFromSmiles(smiles_list[0])
            if mol: st.image(Draw.MolToImage(mol, size=(300, 300)))

        output_single = BytesIO()
        with pd.ExcelWriter(output_single, engine='openpyxl') as writer:
            st.session_state.single_results.to_excel(writer, index=False, sheet_name='Predictions')
        output_single.seek(0)
        st.download_button(
            "Download Single Result", output_single,
            f"{selected_target}_{selected_mode}_prediction.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    # Run all
    if start_all and smiles_list:
        st.warning("Running all targets may take several minutes.")
        with st.spinner("Running all targets..."):
            all_results = []
            progress = st.progress(0)
            for i, (target, mode) in enumerate(ALL_TASKS):
                try:
                    preds, probs = run_prediction(target, mode, smiles_list)
                    ad_results = run_ad(smiles_list, target, mode)
                    if preds is None: continue
                    for j, smi in enumerate(smiles_list):
                        all_results.append({
                            "SMILES": smi, "Target": target, "Mode": mode,
                            "Probability": probs[j],
                            "Outcome": (
                                "Active" if preds[j] == 1
                                else "Inactive" if preds[j] == 0
                                else "Invalid SMILES"
                            ),
                            "Applicability Domain": ad_results[j],
                        })
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
                except Exception as e:
                    st.warning(f"{target}-{mode} failed: {e}")
                progress.progress((i + 1) / len(ALL_TASKS))

            res_df = pd.DataFrame(all_results)

            if original_df is not None:
                res_df = original_df.merge(res_df, on="SMILES", how="left")
            st.session_state.all_results = res_df

    if st.session_state.all_results is not None:
        st.subheader("All Predictions")
        st.dataframe(st.session_state.all_results)
        output_all = BytesIO()
        with pd.ExcelWriter(output_all, engine='openpyxl') as writer:
            st.session_state.all_results.to_excel(writer, index=False, sheet_name='Predictions')
        output_all.seek(0)
        st.download_button(
            "Download Results", output_all,
            "all_predictions.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


if __name__ == "__main__":
    main()
