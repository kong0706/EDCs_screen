import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import pandas as pd
import time

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.base import clone
from sklearn.metrics import make_scorer, accuracy_score, balanced_accuracy_score, \
    roc_auc_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix, precision_recall_curve, auc

from joblib import dump, load, Parallel, delayed
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

OUTER_N_JOBS = int(os.environ.get("ML_OUTER_N_JOBS", "4"))
INNER_N_JOBS = int(os.environ.get("ML_INNER_N_JOBS", "16"))

def split_data(df, sampling_method, random_state):
    """Split raw data; defer sampling to CV and final-fit stages."""
    X = df.iloc[:, 1:-1]
    y = df.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.1,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def sample_training_data(X_train, y_train, sampling_method):
    """Sample the complete outer-training set once for the final plain model."""
    if sampling_method == 'none':
        return X_train, y_train
    if sampling_method == 'rus':
        sampler = RandomUnderSampler(random_state=42)
    elif sampling_method == 'ros':
        sampler = RandomOverSampler(random_state=42)
    else:
        raise ValueError(f"Unsupported sampling_method: {sampling_method}")
    return sampler.fit_resample(X_train, y_train)


def make_sampler(sampling_method):
    """Return the sampler used inside the imbalanced-learn CV Pipeline."""
    if sampling_method == 'none':
        return 'passthrough'
    if sampling_method == 'rus':
        return RandomUnderSampler(random_state=42)
    if sampling_method == 'ros':
        return RandomOverSampler(random_state=42)
    raise ValueError(f"Unsupported sampling_method: {sampling_method}")

lgb_params = {'random_state': [42],
              'objective': ['binary'],
              'boosting_type': ['gbdt'],
              'scale_pos_weight': [1, 1.2, 1.4, 1.6, 1.8, 2],
              'num_leaves': [i for i in range(31, 80, 16)],
              'n_estimators': [i for i in range(100, 501, 100)]}

RF_params = {'random_state': [42],
             'max_depth': [i for i in range(1, 10, 2)],
             'criterion': ['gini'],
             'class_weight': ['balanced', 'balanced_subsample'],
             'n_estimators': [i for i in range(10, 101, 10)]}

SVM_params = {'random_state': [42],
              'kernel': ['rbf'],
              'class_weight': [None, 'balanced'],
              'C': [i * 0.1 for i in range(5, 51, 5)],
              'gamma': ['scale', 'auto', 1e-2, 5e-2, 1e-1, 5e-1]}

xgb_params = {'random_state': [42],
              'booster': ['gbtree'],
              'objective': ['binary:logistic'],
              'max_depth': [i for i in range(1, 10, 2)],
              'learning_rate': [0.01, 0.015, 0.025, 0.05, 0.1],
              'n_estimators': [i for i in range(10, 101, 10)]}

def pr_auc_score(y_true, y_score):
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return auc(recall, precision)

dict_metrics = {
    'AUC': 'roc_auc',
    'PR-AUC': make_scorer(pr_auc_score, needs_threshold=True),
    'ACC': make_scorer(accuracy_score),
    'BA': make_scorer(balanced_accuracy_score),
    'SE': make_scorer(recall_score),
    'SP': make_scorer(recall_score, pos_label=0),
    'F1': make_scorer(f1_score),
    'MCC': make_scorer(matthews_corrcoef)
}

def run_grid_cv(model_name, X_train, y_train, sampling_method, scale=False):
    if model_name == 'lgb':
        base_estimator, base_params = LGBMClassifier(verbose=-1, n_jobs=1), lgb_params
    elif model_name == 'RF':
        base_estimator, base_params = RandomForestClassifier(n_jobs=1), RF_params
    elif model_name == 'SVM':
        base_estimator, base_params = SVC(probability=False, verbose=False), SVM_params
    elif model_name == 'xgb':
        base_estimator, base_params = XGBClassifier(verbosity=0, n_jobs=1), xgb_params
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    # The sampler is inside the CV pipeline, so each validation fold remains
    # untouched.  The scaler is also inside the pipeline for descriptor SVM.
    steps = [('sampler', make_sampler(sampling_method))]
    if model_name == 'SVM' and scale:
        steps.append(('scaler', StandardScaler()))
    steps.append(('model', base_estimator))
    estimator = ImbPipeline(steps)
    params = {f'model__{key}': values for key, values in base_params.items()}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        estimator=estimator,
        param_grid=params,
        cv=skf,
        scoring=dict_metrics,
        refit='MCC',
        n_jobs=INNER_N_JOBS,
        pre_dispatch=INNER_N_JOBS,
    )
    grid.fit(X_train, y_train)

    # Select parameters using the leak-free CV Pipeline, then fit a plain
    # estimator once on the complete outer-training set after one sampling pass.
    X_fit, y_fit = sample_training_data(X_train, y_train, sampling_method)
    selected_model = clone(grid.best_estimator_.named_steps['model'])
    if model_name == 'SVM':
        selected_model.set_params(probability=True)
        if scale:
            final_model = Pipeline([
                ('scaler', StandardScaler()),
                ('svm', selected_model),
            ])
        else:
            final_model = selected_model
    else:
        final_model = selected_model
    final_model.fit(X_fit, y_fit)
    grid.best_estimator_ = final_model

    return grid


def train_one_model_rep(dataset, data_type, sampling_method, model, rep,
                        random_seed, cv_dir, model_dir):
    data_file_path = f"datasets/{dataset}/{data_type}_train/{rep}/{rep}.csv"
    if not os.path.exists(data_file_path):
        print(f"File not found: {data_file_path}, skipping...", flush=True)
        return None

    df = pd.read_csv(data_file_path)
    X_train, X_test, y_train, y_test = split_data(df, sampling_method, random_seed)

    # 仅描述符需标准化，二值指纹保持原样。
    grid = run_grid_cv(
        model,
        X_train,
        y_train,
        sampling_method=sampling_method,
        scale=(rep == 'descriptors'),
    )

    # 保存详细 CV 结果和最佳模型。
    df_cv = pd.DataFrame(grid.cv_results_)
    df_cv.to_excel(f'{cv_dir}/{model}_{rep}.xlsx', index=False)
    model_path = f'{model_dir}/{model}_{rep}.joblib'
    dump(grid.best_estimator_, model_path)

    # 与 refit='MCC' 选出的模型保持一致。
    filtered_row = df_cv[df_cv["rank_test_MCC"] == 1].head(1)

    # 测试集评估。
    metrics_test = test_model(model_path, X_test, y_test)
    metric_names = ['AUC', 'PR-AUC', 'ACC', 'BA', 'SE', 'SP', 'F1', 'MCC']
    test_row = {
        metric: round(metrics_test[metric], 3) for metric in metric_names
    }

    # 外部验证集评估。
    outer_row = None
    outer_path = f"datasets/{dataset}/{data_type}_outer/{rep}/{rep}.csv"
    if os.path.exists(outer_path):
        df_outer = pd.read_csv(outer_path)
        X_outer, y_outer = df_outer.iloc[:, 1:-1], df_outer.iloc[:, -1]
        metrics_outer = test_model(model_path, X_outer, y_outer)
        outer_row = {
            metric: round(metrics_outer[metric], 3) for metric in metric_names
        }

    print(f"Finished {dataset}/{data_type}/{model}/{rep} "
          f"(outer={OUTER_N_JOBS}, inner={INNER_N_JOBS})", flush=True)
    return {
        'model': model,
        'rep': rep,
        'training': filtered_row,
        'test': test_row,
        'outer': outer_row,
    }
    

def test_model(model_path, X_test, y_test):
    """加载模型并评估测试集"""
    model_to_test = load(model_path)
    y_pred = model_to_test.predict(X_test)
    y_proba = model_to_test.predict_proba(X_test)[:, 1] if hasattr(model_to_test, "predict_proba") else None

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    se = cm[1, 1] / (cm[1, 1] + cm[1, 0]) if (cm[1, 1] + cm[1, 0]) > 0 else 0
    sp = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0

    metrics = {
        'AUC': roc_auc_score(y_test, y_proba) if y_proba is not None else 0,
        'PR-AUC': pr_auc_score(y_test, y_proba) if y_proba is not None else 0,
        'ACC': accuracy_score(y_test, y_pred),
        'BA': balanced_accuracy_score(y_test, y_pred),
        'SE': se,
        'SP': sp,
        'F1': f1_score(y_test, y_pred),
        'MCC': matthews_corrcoef(y_test, y_pred)
    }
    return metrics

def calculate_mean_std(file_path, base_out_path, models, reps):
    """计算独立实验的均值和标准差"""
    excel_files = [f for f in os.listdir(file_path) if f.endswith('.xlsx')]
    if not excel_files: return
        
    tasks = ['training', 'test', 'outer']
    metrics = ['AUC', 'PR-AUC', 'ACC', 'BA', 'SE', 'SP', 'F1', 'MCC']
    
    for task in tasks:
        dfs = []
        for file in excel_files:
            try:
                df = pd.read_excel(os.path.join(file_path, file), sheet_name=task)
                dfs.append(df[metrics])
            except ValueError:
                continue
        if not dfs: continue
            
        # 向量化求均值和标准差
        concat_df = pd.concat(dfs)
        mean_df = concat_df.groupby(concat_df.index).mean()
        std_df = concat_df.groupby(concat_df.index).std()
        
        # 还原模型与特征前缀列
        df_labels = pd.DataFrame(columns=['model', 'rep'])
        df_labels['model'] = [m for m in models for _ in reps]
        df_labels['rep'] = reps * len(models)
        
        new_df = pd.DataFrame()
        new_df0 = pd.DataFrame()
        new_df_std = pd.DataFrame()
        
        for metric in metrics:
            new_df[metric] = mean_df[metric].round(3).astype(str) + '±' + std_df[metric].round(3).astype(str)
            new_df0[metric] = mean_df[metric].round(3)
            new_df_std[metric] = std_df[metric].round(3)
            
        df_task = pd.concat([df_labels, new_df], axis=1)
        df0_end = pd.concat([df_labels, new_df0], axis=1)
        df_std_end = pd.concat([df_labels, new_df_std], axis=1)
        
        write_mode = 'w' if task == 'training' else 'a'
        with pd.ExcelWriter(os.path.join(base_out_path, 'results_mean±std.xlsx'), engine='openpyxl', mode=write_mode) as w:
            df_task.to_excel(w, sheet_name=task, index=False)
        with pd.ExcelWriter(os.path.join(base_out_path, 'results_mean.xlsx'), engine='openpyxl', mode=write_mode) as w:
            df0_end.to_excel(w, sheet_name=task, index=False)
        with pd.ExcelWriter(os.path.join(base_out_path, 'results_std.xlsx'), engine='openpyxl', mode=write_mode) as w:
            df_std_end.to_excel(w, sheet_name=task, index=False)


if __name__ == '__main__':
    start_time = time.time()

    models = ['lgb', 'RF', 'SVM', 'xgb'] 
    reps = ['descriptors', 'maccs', 'morgan', 'rdk', 'mol2vec'] 
    random_seeds = [6]
    output_dir = './Baseline_ml'

    run_configs = [
        # Matches results in ./Baseline_ml (71 tasks)
        # sampling = none
        ('5AR1', 'binder', 'none'),
        ('5AR2', 'binder', 'none'),
        ('AR', 'agonist', 'none'),
        ('AR', 'antagonist', 'none'),
        ('AR', 'binder', 'none'),
        ('AhR', 'agonist', 'none'),
        ('CAR', 'agonist', 'none'),
        ('CYP19', 'binder', 'none'),
        ('DIO1', 'binder', 'none'),
        ('DIO2', 'binder', 'none'),
        ('DIO3', 'binder', 'none'),
        ('ERA', 'agonist', 'none'),
        ('ERA', 'antagonist', 'none'),
        ('ERA', 'binder', 'none'),
        ('ERB', 'agonist', 'none'),
        ('ERB', 'antagonist', 'none'),
        ('ERB', 'binder', 'none'),
        ('ERR', 'agonist', 'none'),
        ('ERR', 'antagonist', 'none'),
        ('ERR', 'binder', 'none'),
        ('FXR', 'agonist', 'none'),
        ('FXR', 'antagonist', 'none'),
        ('FXR', 'binder', 'none'),
        ('GR', 'agonist', 'none'),
        ('GR', 'antagonist', 'none'),
        ('GR', 'binder', 'none'),
        ('NIS', 'binder', 'none'),
        ('PPARA', 'agonist', 'none'),
        ('PPARA', 'binder', 'none'),
        ('PPARD', 'agonist', 'none'),
        ('PPARD', 'binder', 'none'),
        ('PPARG', 'agonist', 'none'),
        ('PPARG', 'antagonist', 'none'),
        ('PPARG', 'binder', 'none'),
        ('PR', 'agonist', 'none'),
        ('PR', 'antagonist', 'none'),
        ('PR', 'binder', 'none'),
        ('PXR', 'agonist', 'none'),
        ('PXR', 'binder', 'none'),
        ('RAR', 'agonist', 'none'),
        ('RAR', 'antagonist', 'none'),
        ('RXR', 'agonist', 'none'),
        ('RXR', 'binder', 'none'),
        ('TPO', 'binder', 'none'),
        ('TR', 'antagonist', 'none'),
        ('TSHR', 'agonist', 'none'),
        ('TSHR', 'antagonist', 'none'),

        # sampling = ros
        ('DIO1', 'binder', 'ros'),
        ('ERB', 'agonist', 'ros'),
        ('ERB', 'antagonist', 'ros'),
        ('ERR', 'agonist', 'ros'),
        ('FXR', 'agonist', 'ros'),
        ('FXR', 'antagonist', 'ros'),
        ('NIS', 'binder', 'ros'),
        ('PPARG', 'antagonist', 'ros'),
        ('PR', 'agonist', 'ros'),
        ('RAR', 'agonist', 'ros'),
        ('RXR', 'agonist', 'ros'),
        ('TSHR', 'antagonist', 'ros'),

        # sampling = rus
        ('DIO1', 'binder', 'rus'),
        ('ERB', 'agonist', 'rus'),
        ('ERB', 'antagonist', 'rus'),
        ('ERR', 'agonist', 'rus'),
        ('FXR', 'agonist', 'rus'),
        ('FXR', 'antagonist', 'rus'),
        ('NIS', 'binder', 'rus'),
        ('PPARG', 'antagonist', 'rus'),
        ('PR', 'agonist', 'rus'),
        ('RAR', 'agonist', 'rus'),
        ('RXR', 'agonist', 'rus'),
        ('TSHR', 'antagonist', 'rus'),
    ]

    for dataset, data_type, sampling_method in run_configs:
        print(f"Starting ML Task: Target={dataset}, Task={data_type}, Sampling={sampling_method}")

        # 输出结果目录
        base_path = f'{output_dir}/{dataset}/{data_type}/{sampling_method}'
        results_all_dir = f'{base_path}/results_all'
        results_10to1_dir = f'{base_path}/results_10to1'
        os.makedirs(results_all_dir, exist_ok=True)
        os.makedirs(results_10to1_dir, exist_ok=True)

        # N次独立实验循环
        for i, random_seed in enumerate(random_seeds, 1):
            # 检查该 replicate 是否已完成：results_{i}.xlsx 存在即跳过
            res_file = f'{results_all_dir}/results_{i}.xlsx'
            if os.path.exists(res_file):
                print(f"--- Replicate {i}/{len(random_seeds)} (Seed {random_seed}) already done, skipping ---")
                continue

            print(f"--- Running Replicate {i}/{len(random_seeds)} with Seed {random_seed} ---")
            cv_dir = f'{base_path}/cv_results/Replicate_{i}'
            model_dir = f'{base_path}/final_models/Replicate_{i}'
            os.makedirs(cv_dir, exist_ok=True)
            os.makedirs(model_dir, exist_ok=True)

            # 并行执行 20 个 model/representation 组合：
            # 4 个外层任务 × 每个 GridSearchCV 16 个内层 worker。
            task_args = [
                (dataset, data_type, sampling_method, model, rep,
                 random_seed, cv_dir, model_dir)
                for model in models
                for rep in reps
            ]
            task_results = Parallel(
                n_jobs=OUTER_N_JOBS,
                backend='loky',
                pre_dispatch=OUTER_N_JOBS,
                verbose=10,
            )(
                delayed(train_one_model_rep)(*args)
                for args in task_args
            )
            task_results = [result for result in task_results if result is not None]

            metric_names = ['AUC', 'PR-AUC', 'ACC', 'BA', 'SE', 'SP', 'F1', 'MCC']
            df_result_training = pd.concat(
                [result['training'] for result in task_results],
                ignore_index=True,
            ) if task_results else pd.DataFrame()
            df_result_test = pd.DataFrame(
                [result['test'] for result in task_results],
                columns=metric_names,
            )
            outer_results = [
                result for result in task_results if result['outer'] is not None
            ]
            df_result_outer = pd.DataFrame(
                [result['outer'] for result in outer_results],
                columns=metric_names,
            )

            # 写入 Replicate 数据
            if not df_result_training.empty:
                df_training = pd.DataFrame(columns=['model', 'rep', 'AUC', 'PR-AUC', 'ACC', 'BA', 'SE', 'SP', 'F1', 'MCC'])
                for metric in ['AUC', 'PR-AUC', 'ACC', 'BA', 'SE', 'SP', 'F1', 'MCC']:
                    df_training[metric] = (df_result_training['mean_test_' + metric].round(3))
                    df_training[metric + '_std'] = (df_result_training['std_test_' + metric].round(3))
                df_training['model'] = [result['model'] for result in task_results]
                df_training['rep'] = [result['rep'] for result in task_results]

                df_result_test.insert(0, 'model', [result['model'] for result in task_results])
                df_result_test.insert(1, 'rep', [result['rep'] for result in task_results])

                res_path = f'{results_all_dir}/results_{i}.xlsx'
                df_training.to_excel(res_path, sheet_name='training', index=False)
                with pd.ExcelWriter(res_path, engine='openpyxl', mode='a') as writer:
                    df_result_test.to_excel(writer, sheet_name='test', index=False)
                    if not df_result_outer.empty:
                        df_result_outer.insert(0, 'model', [result['model'] for result in outer_results])
                        df_result_outer.insert(1, 'rep', [result['rep'] for result in outer_results])
                        df_result_outer.to_excel(writer, sheet_name='outer', index=False)

        calculate_mean_std(results_all_dir, results_10to1_dir, models, reps)

    end_time = time.time()
    elapsed_time = end_time - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
    print(f"\nAll ML tasks finished! Total run time: {hours} h/{minutes} min/{seconds} s")
