import optuna
from optuna.samplers import TPESampler

import json
from optuna.trial import Trial
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
import torch
from torch_geometric.loader import DataLoader
import numpy as np
import random
import os

from utils import LoadDataset
from torch_geometric.nn.models import AttentiveFP
from model import GraphTransformerModel, GINModel, GCNModel, GATModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

def split_tune_graph(dataset, val_relative_size=0.1 / 0.9, random_state=6):
    dataset = list(dataset)
    indices = np.arange(len(dataset))
    labels = np.asarray(
        [int(data.y.item()) for data in dataset],
        dtype=int
    )

    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_relative_size,
        random_state=random_state,
        stratify=labels
    )

    train_graphs = [dataset[int(i)] for i in train_idx]
    val_graphs = [dataset[int(i)] for i in val_idx]

    return train_graphs, val_graphs

def train_one_epoch(model, train_loader, optimizer, loss_fn, device):
    model.train()
    epoch_loss = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x.float(), data.edge_index.long(), data.edge_attr.float(), data.batch.long())
        labels = data.y.float().to(device)
        loss = loss_fn(out.view(-1), labels.view(-1))
        # loss = loss_fn(out.squeeze(), labels)  
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(train_loader)

def validate_model(model, val_loader, loss_fn, device):
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for data in val_loader:
            data = data.to(device)
            out = model(data.x.float(), data.edge_index.long(), data.edge_attr.float(), data.batch.long())
            # val_loss += loss_fn(out.squeeze(), data.y.float().to(device)).item()
            val_loss += loss_fn(out.view(-1), data.y.float().to(device).view(-1)).item()
    return val_loss / len(val_loader) 

def objective(trial: Trial, dataset, model_class, sampling_method):
    hidden_channels = trial.suggest_categorical('hidden_channels', [16, 32, 64, 128])
    num_layers = trial.suggest_int('num_layers', 1, 5) 
    dropout = trial.suggest_categorical('dropout', [0.2, 0.5])
    lr = trial.suggest_categorical('lr', [0.01, 0.001, 0.0001])
    weight_decay = trial.suggest_categorical('weight_decay', [0.0001, 0.00001, 0.001])
    gamma = trial.suggest_categorical('gamma', [0.995, 0.9, 0.8, 0.5, 1])
    pos_weight = trial.suggest_float('pos_weight', 1.0, 2.0) 
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256]) 

    if model_class == GraphTransformerModel:
        n_heads = trial.suggest_int('n_heads', 1, 5)
        model = model_class(in_channels=32, hidden_channels=hidden_channels, out_channels=1,
                            edge_dim=11, num_layers=num_layers, dropout=dropout, n_heads=n_heads)
    elif model_class == AttentiveFP:
        num_timesteps = trial.suggest_int('num_timesteps', 1, 5)
        model = model_class(in_channels=32, hidden_channels=hidden_channels, out_channels=1,
                            edge_dim=11, num_layers=num_layers, dropout=dropout, num_timesteps=num_timesteps)
    else:
        model = model_class(in_channels=32, hidden_channels=hidden_channels, out_channels=1,
                            edge_dim=11, num_layers=num_layers, dropout=dropout)

    train_graphs, val_graphs = split_tune_graph(dataset)

    if sampling_method == 'rus':
        X_train = np.arange(len(train_graphs)).reshape(-1, 1)
        y_train = np.asarray(
            [int(data.y.item()) for data in train_graphs],
            dtype=int
        )

        rus = RandomUnderSampler(random_state=42)
        X_sampled, _ = rus.fit_resample(X_train, y_train)

        train_graphs = [
            train_graphs[int(i[0])] for i in X_sampled
        ]

    elif sampling_method == 'ros':
        X_train = np.arange(len(train_graphs)).reshape(-1, 1)
        y_train = np.asarray(
            [int(data.y.item()) for data in train_graphs],
            dtype=int
        )

        ros = RandomOverSampler(random_state=42)
        X_sampled, _ = ros.fit_resample(X_train, y_train)

        train_graphs = [
            train_graphs[int(i[0])] for i in X_sampled
        ]

    train_loader = DataLoader(
        train_graphs,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_graphs,
        batch_size=batch_size,
        shuffle=False
    )

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32).to(device))

    best_loss = float('inf')
    early_stopping_counter = 0
    patience = 4

    for epoch in range(200):
        if early_stopping_counter <= patience:

            _ = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
            
            if (epoch + 1) % 5 == 0:
                val_loss = validate_model(model, val_loader, loss_fn, device)
                print(f"Epoch [{epoch + 1}/200] | Validation Loss {val_loss:.4f}")
                
                trial.report(val_loss, step=epoch)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

                if val_loss < best_loss:
                    best_loss = val_loss
                    early_stopping_counter = 0
                else:
                    early_stopping_counter += 1

            scheduler.step()
        else:
            print("Early stopping due to no improvement.")
            break

    return best_loss  

model_name_map = {
    'GraphTransformerModel': "GT",
    'GINModel': "GIN",
    'GCNModel': "GCN",
    'GATModel': "GAT",
    'AttentiveFP': "AFP"
}

def hyperparameter_search(datasets, subfolder_name, output_dir='./best_hyperparameters', sampling_methods=['none','rus','ros']):
    best_params = {}
    for dataset_name, dataset in datasets.items():
        for sampling_method in sampling_methods:
            for model_class in [GraphTransformerModel, GINModel, GCNModel, GATModel, AttentiveFP]:# model:GraphTransformerModel, GINModel, GCNModel, GATModel, AttentiveFP
                sampler = TPESampler(seed=42)
                model_name = model_name_map[model_class.__name__]
                study_name = f"{dataset_name}_{sampling_method}_{model_name}"
                study = optuna.create_study(direction='minimize',study_name=study_name,sampler=sampler,pruner=optuna.pruners.MedianPruner())
                # study = optuna.create_study(direction='minimize',study_name=study_name,sampler=sampler)
                study.optimize(lambda trial: objective(trial, dataset, model_class, sampling_method), n_trials=30, n_jobs=1)
                best_params[study_name] = study.best_params
    output_file = os.path.join(output_dir, f'{subfolder_name}_best_hyperparameters.json')
    
    if os.path.exists(output_file):
        with open(output_file, 'r') as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = {}
    else:
        existing = {}
    existing.update(best_params)
    with open(output_file, 'w') as f:
        json.dump(existing, f, indent=4)

set_seed(0)
CUSTOM_OUTPUT_DIR = './best_hyperparameters'
os.makedirs(CUSTOM_OUTPUT_DIR, exist_ok=True)

run_configs = [
    # Matches results in ./best_hyperparameters (71 tasks)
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

for subfolder, task, sampling_method in run_configs:
    print(f"Starting Task: Subfolder={subfolder}, Task={task}, Sampling={sampling_method}")

    dataset_path = os.path.join('datasets', subfolder)
    
    full_dataset = LoadDataset(
        root=os.path.join(dataset_path, f'{task}_train'),
        raw_filename=f'{task}_train.xlsx'
    )

    all_indices = np.arange(len(full_dataset))
    labels = np.asarray(
        [int(data.y.item()) for data in full_dataset],
        dtype=int
    )

    outer_train_idx, outer_test_idx = train_test_split(
        all_indices,
        test_size=0.1,
        random_state=6,
        stratify=labels
    )

    # 只保留 outer train，outer test 不传入调参函数
    outer_train_dataset = [
        full_dataset[int(i)] for i in outer_train_idx
    ]

    datasets = {
        task: outer_train_dataset
    }
    
    hyperparameter_search(
        datasets=datasets, 
        subfolder_name=subfolder, 
        output_dir=CUSTOM_OUTPUT_DIR, 
        sampling_methods=[sampling_method]
    )