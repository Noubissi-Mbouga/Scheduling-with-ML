import torch
import json
import pandas as pd
import torch
from torch_geometric.data import Data
from scheduling.modele.train_gnn_final import SchedulingGNN, load_scheduling_data

#from visualisation import plot_gantt # Remplace 'visualisation' par le nom réel de ton fichier

def repair_with_priority(durations_dict, precedences, R, ai_priorities):
    task_ids = sorted(durations_dict.keys(), key=lambda x: int(x[1:]))
    n = len(task_ids)
    task_to_idx = {tid: i for i, tid in enumerate(task_ids)}
    idx_to_task = {i: tid for i, tid in enumerate(task_ids)}
    
    repaired_starts = {}
    finished_tasks = {} # task_id_string: end_time
    
    # Trier les indices par priorité d'IA
    priority_order = sorted(range(n), key=lambda i: ai_priorities[i])
    tasks_to_schedule = priority_order.copy()
    
    while tasks_to_schedule:
        for i in tasks_to_schedule:
            tid = idx_to_task[i]
            # Vérifier les prédécesseurs
            preds = [p[0] for p in precedences if p[1] == tid]
            
            if all(p in finished_tasks for p in preds):
                t_earliest = 0
                if preds:
                    t_earliest = max(finished_tasks[p] for p in preds)
                
                t = t_earliest
                while True:
                    # Vérifier R (tracteurs disponibles)
                    active = sum(1 for task, start in repaired_starts.items() 
                                 if start <= t < finished_tasks[task])
                    
                    if active < R:
                        repaired_starts[tid] = t
                        finished_tasks[tid] = t + durations_dict[tid]
                        tasks_to_schedule.remove(i)
                        break
                    t += 1
                break
    return repaired_starts

# 1. Préparation de l'entrée pour le modèle (Vraie prédiction)
def predict_priorities(model, durations_dict, precedences, R):
    # On détecte dynamiquement le nombre de tâches et leurs IDs
    # On trie pour s'assurer que T10 vient après T9 (tri naturel)
    task_ids = sorted(durations_dict.keys(), key=lambda x: int(x[1:]))
    n_tasks = len(task_ids)
    task_map = {tid: i for i, tid in enumerate(task_ids)}
    
    node_features = []
    for tid in task_ids:
        duration = durations_dict[tid]
        # Degré de dépendance (E)
        degree = sum(1 for p in precedences if p[0] == tid)
        node_features.append([duration, degree])
    
    x = torch.tensor(node_features, dtype=torch.float)
    
    # Normalisation relative (Crucial pour le transfert !)
    max_p = x[:, 0].max() if x[:, 0].max() > 0 else 1.0
    x[:, 0] = x[:, 0] / max_p
    
    # Construction des arêtes (E) - S'adapte à n'importe quel nombre de liens
    edge_index = torch.tensor([[task_map[p[0]], task_map[p[1]]] for p in precedences], 
                              dtype=torch.long).t().contiguous()
    
    data = Data(x=x, edge_index=edge_index)
    
    model.eval()
    with torch.no_grad():
        priorities = model(data)
    
    # Gestion du cas où il n'y a qu'une tâche (squeeze pourrait supprimer trop de dimensions)
    if priorities.dim() == 0:
        return [priorities.item()]
    return priorities.tolist()

