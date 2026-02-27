import pandas as pd
import torch
import json
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv

# 1. PRÉPARATION DES DONNÉES AMÉLIORÉE
def load_scheduling_data(csv_path):
    df = pd.read_csv(csv_path)
    data_list = []

    for _, row in df.iterrows():
        # Désérialisation des données
        durations_dict = json.loads(row['durations'])
        precedences = json.loads(row['precedences'])
        #start_times = json.loads(row['start_times'])
        R = row['R']

        if isinstance(row['start_times'], str):
            start_times = json.loads(row['start_times'])
        else:
            start_times = [] # Ou une autre valeur par défaut si la donnée est manquante

        # 1. Identifier dynamiquement les IDs de tâches présents
        # On les trie (T1, T2... T10, T11...) pour garder un ordre cohérent
        task_ids = sorted(durations_dict.keys(), key=lambda x: int(x[1:]))
        task_map = {tid: i for i, tid in enumerate(task_ids)}
        num_tasks = len(task_ids)

        # 2. Calcul des caractéristiques de nœuds (x)
        node_features = []
        for tid in task_ids:
            duration = durations_dict[tid]
            # Degré de dépendance dynamique
            degree = sum(1 for p in precedences if p[0] == tid)
            node_features.append([duration, degree])

        x = torch.tensor(node_features, dtype=torch.float)
        
        # Normalisation locale (Max de l'instance actuelle)
        max_p = x[:, 0].max() if x[:, 0].max() > 0 else 1.0
        x[:, 0] = x[:, 0] / max_p
        
        # 3. Construction des arêtes (edge_index) dynamique
        edge_index = torch.tensor(
            [[task_map[src], task_map[dst]] for src, dst in precedences], 
            dtype=torch.long
        ).t().contiguous()
        
        # 4. Cibles (y) dynamiques
        H = sum(durations_dict.values())
        y = torch.tensor(
            [start_times[tid] for tid in task_ids], 
            dtype=torch.float
        ) / H

        data_list.append(Data(x=x, edge_index=edge_index, y=y, R=torch.tensor([R], dtype=torch.float)))
    
    return data_list
    
# 2. ARCHITECTURE GNN (CONFORME AUX REMARQUES DU PROFESSEUR)
class SchedulingGNN(torch.nn.Module):
    def __init__(self):
        super(SchedulingGNN, self).__init__()
        # Entrée : [durée_norm, degré_dépendance]
        self.conv1 = GCNConv(2, 128)
        self.conv2 = GCNConv(128, 64)
        self.fc1 = torch.nn.Linear(64, 32)
        self.fc2 = torch.nn.Linear(32, 1)

    
    def forward(self, data):
        x, edge_index = data.x, data.edge_index # Le 'batch' n'est utile que pour le pooling global
     
        # 1. Le Message Passing : Propagation des contraintes dans le graphe
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
     
        # 2. Passage par les couches denses pour affiner le score de priorité
        x = F.relu(self.fc1(x))
        out = torch.sigmoid(self.fc2(x)) # Utilise bien fc2 ici
        
        return out.squeeze()    

# 3. ENTRAÎNEMENT
