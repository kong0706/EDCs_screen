import os
import time
import copy
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, balanced_accuracy_score
from sklearn.metrics import matthews_corrcoef, precision_recall_curve, auc, f1_score
from sklearn.metrics import confusion_matrix

import torch
from torch_geometric.loader import DataLoader

import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

from utils import LoadDataset
from torch_geometric.nn.models import AttentiveFP
from model import GraphTransformerModel, GINModel, GCNModel, GATModel

import random
import json  

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_SPLITS = 5

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

def graph_labels(dataset):
    return np.asarray(
        [int(data.y.item()) for data in dataset],
        dtype=int
    )

def sample_graphs(graphs, sampling_method):
    graphs = list(graphs)
    if sampling_method == 'none':
        return graphs

    X = np.arange(len(graphs)).reshape(-1, 1)
    y = graph_labels(graphs)
    sampler = {
        'rus': RandomUnderSampler(random_state=42),
        'ros': RandomOverSampler(random_state=42),
    }[sampling_method]
    X_sampled, _ = sampler.fit_resample(X, y)
    return [graphs[int(i[0])] for i in X_sampled]

def split_graph(dataset, test_size=0.1, val_size=0.1, random_state=None):
    dataset = list(dataset)
    indices = np.arange(len(dataset))
    labels = graph_labels(dataset)

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )

    val_relative_size = val_size / (1.0 - test_size)

    train_idx, val_idx = train_test_split(
        train_idx,
        test_size=val_relative_size,
        random_state=42,
        stratify=labels[train_idx]
    )

    train_graphs = [dataset[int(i)] for i in train_idx]
    val_graphs = [dataset[int(i)] for i in val_idx]
    test_graphs = [dataset[int(i)] for i in test_idx]

    return train_graphs, val_graphs, test_graphs

def calculate_metrics(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()
    SE = TP / (TP + FN) if (TP + FN) != 0 else 0
    SP = TN / (TN + FP) if (TN + FP) != 0 else 0
    ACC = accuracy_score(y_true, y_pred)
    BA = balanced_accuracy_score(y_true, y_pred)
    F1 = f1_score(y_true, y_pred)
    MCC = matthews_corrcoef(y_true, y_pred)
    AUC = roc_auc_score(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    PR_AUC = auc(recall, precision)
    return AUC, PR_AUC, ACC, BA, SE, SP, F1, MCC

def train_one_epoch(model, train_loader, optimizer, loss_fn, device):
    model.train()
    epoch_loss = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x.float(), data.edge_index.long(), data.edge_attr.float(), data.batch.long())
        labels = data.y.float().to(device)
        loss = loss_fn(out.view(-1), labels.view(-1))
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(train_loader)

def train_model(model, train_loader, val_loader, optimizer, scheduler, loss_fn, device, patience=4):
    best_loss = float('inf')
    early_stopping_counter = 0
    best_model_state_dict = None
    best_metrics = None
    best_epoch = 0

    for epoch in range(200):  
        if early_stopping_counter <= patience:
            avg_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
            if (epoch + 1) % 20 == 0:
                print(f"Epoch [{epoch + 1}/200], Loss: {avg_loss:.4f}")
            if (epoch + 1) % 5 == 0:
                val_loss, metrics = evaluate_model(model, val_loader, loss_fn, device)
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_model_state_dict = copy.deepcopy(model.state_dict())
                    best_metrics = metrics
                    best_epoch = epoch + 1
                    early_stopping_counter = 0
                else:
                    early_stopping_counter += 1
            scheduler.step()
        else:
            print("Early stopping due to no improvement.")
            break
        
    model.load_state_dict(best_model_state_dict)
    return model, best_metrics, best_epoch

def train_fixed_epochs(model, train_loader, optimizer, scheduler, loss_fn, device, num_epochs):
    for epoch in range(num_epochs):
        avg_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        if (epoch + 1) % 20 == 0 or (epoch + 1) == num_epochs:
            print(f"[Refit] Epoch [{epoch + 1}/{num_epochs}], Loss: {avg_loss:.4f}")
        scheduler.step()
    return model

def evaluate_model(model, data_loader, loss_fn, device):
    model.eval()
    total_loss = 0
    y_pred = []
    y_true = []
    y_prob = []
    with torch.no_grad():
        for data in data_loader:
            data = data.to(device)
            out = model(data.x.float(), data.edge_index.long(), data.edge_attr.float(), data.batch.long())
            prob = torch.sigmoid(out).view(-1).cpu().numpy()
            predicted = (prob >= 0.5).astype(int)
            y_pred.extend(predicted)
            y_true.extend(data.y.cpu().numpy())
            y_prob.extend(prob)
            total_loss += loss_fn(out.view(-1), data.y.float().to(device).view(-1)).item()
    metrics = calculate_metrics(y_true, y_pred, y_prob)
    return total_loss / len(data_loader), metrics


def calculate_mean_std_graph(file_path, base_out_path, models):
    """适配图模型架构的均值和标准差计算"""
    excel_files = [f for f in os.listdir(file_path) if f.endswith('.xlsx')]
    if not excel_files: return
        
    tasks = ['Training', 'Test']
    metrics = ['AUC', 'PR-AUC', 'ACC', 'BA', 'SE', 'SP', 'F1', 'MCC']
    
    for task in tasks:
        dfs = []
        for file in excel_files:
            try:
                df = pd.read_excel(os.path.join(file_path, file), sheet_name=task)
                metric_df = df[metrics].apply(pd.to_numeric, errors='coerce')
                dfs.append(metric_df)
            except ValueError:
                continue
        if not dfs: continue
            
        # 向量化求均值和标准差
        concat_df = pd.concat(dfs)
        mean_df = concat_df.groupby(concat_df.index).mean()
        std_df = concat_df.groupby(concat_df.index).std()
        
        # 还原模型名称列
        df_labels = pd.DataFrame(columns=['Model'])
        df_labels['Model'] = models
        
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
        
        write_mode = 'w' if task == 'Training' else 'a'
        with pd.ExcelWriter(os.path.join(base_out_path, 'results_mean±std.xlsx'), engine='openpyxl', mode=write_mode) as w:
            df_task.to_excel(w, sheet_name=task, index=False)
        with pd.ExcelWriter(os.path.join(base_out_path, 'results_mean.xlsx'), engine='openpyxl', mode=write_mode) as w:
            df0_end.to_excel(w, sheet_name=task, index=False)
        with pd.ExcelWriter(os.path.join(base_out_path, 'results_std.xlsx'), engine='openpyxl', mode=write_mode) as w:
            df_std_end.to_excel(w, sheet_name=task, index=False)


def train_with_best_params(datasets, target, random_seeds, sampling_methods, output_dir='./Baseline_gnn', best_params_dir='./best_hyperparameters'):
    best_params_file = os.path.join(best_params_dir, f'{target}_best_hyperparameters.json')
    with open(best_params_file, 'r') as f:
        best_params = json.load(f)

    model_name_map = {
        GraphTransformerModel: "GT",
        GINModel: "GIN",
        GCNModel: "GCN",
        GATModel: "GAT",
        AttentiveFP: "AFP"
    }
    model_names_list = list(model_name_map.values())

    for dataset_name, dataset in datasets.items():
        for sampling_method in sampling_methods: 
            print("*"*100)
            print(f"Task: {target} | {dataset_name} | {sampling_method}")
            print("*"*100)

            # 创建多轮实验结果存放目录
            base_out_path = f"{output_dir}/{target}/{dataset_name}/{sampling_method}/graph_results"
            results_all_dir = os.path.join(base_out_path, "results_all")
            results_mean_std_dir = os.path.join(base_out_path, "results_mean_std")
            os.makedirs(results_all_dir, exist_ok=True)
            os.makedirs(results_mean_std_dir, exist_ok=True)

            # N次独立重复实验循环
            for i, random_seed in enumerate(random_seeds, 1):
                print(f"--- Running Replicate {i}/{len(random_seeds)} with Seed {random_seed} ---")
                set_seed(0) # 控制全局随机种子
                
                all_results = {
                    'training': [],
                    'test': []
                }
                
                model_save_dir = f"{output_dir}/{target}/{dataset_name}/{sampling_method}/graph_models/Replicate_{i}"
                os.makedirs(model_save_dir, exist_ok=True)
                cv_save_dir = f"{output_dir}/{target}/{dataset_name}/{sampling_method}/graph_results/cv_results/Replicate_{i}"
                os.makedirs(cv_save_dir, exist_ok=True)

                for model_class, model_name in model_name_map.items():  
                    print(f"Training {model_name}...")
                    
                    study_name = f"{dataset_name}_{sampling_method}_{model_name}"
                    params = best_params[study_name]  
                    metrics_names = ['AUC', 'PR-AUC', 'ACC', 'BA', 'SE', 'SP', 'F1', 'MCC']
                    
                    def create_model():
                        if model_class == GraphTransformerModel:
                            return model_class(in_channels=32, hidden_channels=params['hidden_channels'], out_channels=1,
                                               edge_dim=11, num_layers=params['num_layers'], dropout=params['dropout'],
                                               n_heads=params['n_heads'])
                        if model_class == AttentiveFP:
                            return model_class(in_channels=32, hidden_channels=params['hidden_channels'], out_channels=1,
                                               edge_dim=11, num_layers=params['num_layers'], dropout=params['dropout'],
                                               num_timesteps=params['num_timesteps'])
                        return model_class(in_channels=32, hidden_channels=params['hidden_channels'], out_channels=1,
                                           edge_dim=11, num_layers=params['num_layers'], dropout=params['dropout'])

                    def make_optimizer(model):
                        optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])
                        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=params['gamma'])
                        return optimizer, scheduler

                    # 数据划分受 random_seed 控制：先切出 10% test，剩余 90% 用于 K 折
                    raw_train_graphs, val_graphs, test_graphs = split_graph(dataset, random_state=random_seed)
                    outer_train_graphs = list(raw_train_graphs) + list(val_graphs)
                    outer_train_labels = graph_labels(outer_train_graphs)

                    loss_fn = torch.nn.BCEWithLogitsLoss(
                        pos_weight=torch.tensor([params['pos_weight']], dtype=torch.float32).to(device))

                    # 阶段一：在 90% 内部做 K 折，逐折早停并记录最优 epoch 与验证指标
                    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
                    fold_metrics, fold_epochs, fold_rows = [], [], []
                    for fold_idx, (fold_train_idx, fold_val_idx) in enumerate(
                            skf.split(np.zeros(len(outer_train_graphs)), outer_train_labels), start=1):
                        set_seed(0)
                        fold_model = create_model().to(device)
                        fold_optimizer, fold_scheduler = make_optimizer(fold_model)
                        fold_train_graphs = sample_graphs(
                            [outer_train_graphs[j] for j in fold_train_idx], sampling_method)
                        fold_train_loader = DataLoader(fold_train_graphs, batch_size=params['batch_size'], shuffle=True)
                        fold_val_loader = DataLoader(
                            [outer_train_graphs[j] for j in fold_val_idx], batch_size=params['batch_size'], shuffle=False)
                        _, fold_best_metrics, fold_best_epoch = train_model(
                            fold_model, fold_train_loader, fold_val_loader,
                            fold_optimizer, fold_scheduler, loss_fn, device)
                        fold_metrics.append(fold_best_metrics)
                        fold_epochs.append(fold_best_epoch)
                        fold_rows.append({
                            'fold': fold_idx,
                            'selected_epoch': fold_best_epoch,
                            **{name: f"{value:.3f}" for name, value in zip(metrics_names, fold_best_metrics)}
                        })
                        print(f"Fold {fold_idx}/{N_SPLITS}: selected epoch = {fold_best_epoch}")
                        del fold_model
                        if device.type == 'cuda':
                            torch.cuda.empty_cache()

                    fold_metrics_arr = np.asarray(fold_metrics, dtype=float)
                    cv_mean = fold_metrics_arr.mean(axis=0)
                    cv_std = fold_metrics_arr.std(axis=0)
                    selected_epoch = int(round(float(np.mean(fold_epochs))))
                    print(f"{model_name}: CV selected epoch = {selected_epoch} (folds={fold_epochs})")
                    pd.DataFrame(fold_rows).to_excel(os.path.join(cv_save_dir, f"{model_name}.xlsx"), index=False)

                    # 阶段二：用完整 90%，按 CV 选定的 epoch 从零重训
                    set_seed(0)
                    final_model = create_model().to(device)
                    optimizer, scheduler = make_optimizer(final_model)
                    refit_graphs = sample_graphs(outer_train_graphs, sampling_method)
                    refit_loader = DataLoader(refit_graphs, batch_size=params['batch_size'], shuffle=True)
                    final_model = train_fixed_epochs(
                        final_model, refit_loader, optimizer, scheduler, loss_fn, device, max(selected_epoch, 1))

                    test_loader = DataLoader(test_graphs, batch_size=params['batch_size'], shuffle=False)
                    _, test_metrics = evaluate_model(final_model, test_loader, loss_fn, device)

                    # 保存该轮重训后的模型参数
                    torch.save(final_model.state_dict(), os.path.join(model_save_dir, f"{model_name}.pth"))

                    # 整理该轮指标：Training 记录 K 折 CV 的均值与标准差
                    training_row = {'Model': model_name}
                    for k, name in enumerate(metrics_names):
                        training_row[name] = float(cv_mean[k])
                        training_row[name + '_std'] = float(cv_std[k])
                    all_results['training'].append(training_row)
                    all_results['test'].append({
                        'Model': model_name,
                        **{name: float(value) for name, value in zip(metrics_names, test_metrics)}
                    })

                # 将单次结果写入 results_all
                results_path = os.path.join(results_all_dir, f"results_{i}.xlsx")
                with pd.ExcelWriter(results_path) as writer:
                    pd.DataFrame(all_results['training']).to_excel(writer, sheet_name='Training', index=False)
                    pd.DataFrame(all_results['test']).to_excel(writer, sheet_name='Test', index=False)

            # 完成重复后，自动计算多维指标平均与方差
            calculate_mean_std_graph(results_all_dir, results_mean_std_dir, model_names_list)


def run_one_config(config, random_seeds, output_dir, best_params_dir):
    """在一个子进程中完成一个 target/task/sampling 任务。"""
    target, task, sampling_method = config
    print(
        f"[PID {os.getpid()}] Starting Training: "
        f"Target={target}, Task={task}, Sampling={sampling_method}",
        flush=True
    )

    folder_name = f'{task}_train'
    file_name = f'{task}_train.xlsx'
    datasets = {
        task: LoadDataset(
            root=f'./datasets/{target}/{folder_name}',
            raw_filename=file_name
        )
    }

    train_with_best_params(
        datasets=datasets,
        target=target,
        random_seeds=random_seeds,
        sampling_methods=[sampling_method],
        output_dir=output_dir,
        best_params_dir=best_params_dir
    )

    print(
        f"[PID {os.getpid()}] Finished: "
        f"Target={target}, Task={task}, Sampling={sampling_method}",
        flush=True
    )
    return config


# 定义所有特定的任务配置，格式为 (核受体目录名/target, 数据集名/task, 采样方法)
run_configs = [
    # Matches results in ./Baseline_gnn (71 tasks)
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


def main():
    start_time = time.time()
    random_seeds = [6]
    output_dir = './Baseline_gnn'
    best_params_dir = './best_hyperparameters'
    max_workers = 4

    # 每个 worker 独占一个任务；同一时刻最多在 GPU 上运行 2 个任务。
    ctx = mp.get_context('spawn')
    future_configs = {}
    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=ctx
    ) as executor:
        for config in run_configs:
            future = executor.submit(
                run_one_config,
                config,
                random_seeds,
                output_dir,
                best_params_dir
            )
            future_configs[future] = config

        completed = 0
        for future in as_completed(future_configs):
            config = future_configs[future]
            try:
                future.result()
                completed += 1
                print(
                    f"Completed {completed}/{len(run_configs)}: "
                    f"{config}",
                    flush=True
                )
            except Exception as exc:
                print(
                    f"FAILED: {config}: {type(exc).__name__}: {exc}",
                    flush=True
                )

    elapsed_time = time.time() - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
    print(
        f"\nAll tasks finished! Total run time: "
        f"{hours} h/{minutes} min/{seconds} s"
    )


if __name__ == '__main__':
    mp.freeze_support()
    main()
