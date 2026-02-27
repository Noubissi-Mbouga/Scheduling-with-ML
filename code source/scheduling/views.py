from django.shortcuts import render
from django.http import JsonResponse
import json
import torch
from scheduling.modele.validate_and_repair import predict_priorities, repair_with_priority
from scheduling.modele.train_gnn_final import SchedulingGNN

# Charger le modèle une seule fois au démarrage
MODEL = SchedulingGNN()
MODEL.load_state_dict(torch.load('model_gnn_final.pth'))
MODEL.eval()

def index(request):
    return render(request, 'index.html')

def solve_scheduling(request):
    if request.method == 'POST':
        data = json.loads(request.body)
        durations_dict = data['durations'] # ex: {"T0": 5, "T1": 3}
        precedences = data['precedences']   # ex: [["T0", "T1"]]
        R = int(data['R'])
        
        # 1. IA : Calcul des priorités
        ai_output = predict_priorities(MODEL, durations_dict, precedences, R)
        
        # 2. Garde-fou : Réparation
        final_schedule = repair_with_priority(durations_dict, precedences, R, ai_output)
        
        return JsonResponse({'schedule': final_schedule})