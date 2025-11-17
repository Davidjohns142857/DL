import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import json
from datetime import datetime
import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.models.Shared import SharedModel
from src.models.Combined import CombinedModel
from src.models.FC import FC1_network, FC2_network
from src.models.SDF import Network1_SDF, Simple_SDF
from src.models.Policy import Network_Barz, Network_Bari
from configs.const import Config    
cst = Config()


class ModelInitializer:
    def __init__(self, param_file: str, device: torch.device):
        self.device = device
        self.param_file = param_file

        self.params = self._load_params()
        self.train_param = self.params.get("train_parameter", {})
        self.beta = cst.BETA
        self.gamma = cst.GAMMA
        self.kappa = cst.KAPPA
        self.sigma = cst.SIGMA

        self.models = self._get_model()
        self.optimizers = self._initialize_optimizers()
        self.schedulers = self._initialize_schedulers()
        self.model_sdf_simple = Simple_SDF(self.beta)

        # 自动创建 log 目录
        self.timestamp = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        self.logdir = f"checkpoints/run_{self.timestamp}"
        os.makedirs(self.logdir, exist_ok=True)

    def _load_params(self):
        with open(self.param_file) as f:
            return json.load(f)

    def _initialize_optimizers(self):
        print("Initializing optimizers...")
        opt_params = self.params['optimizer']
        models = self.models
        try :

            return {
                'PI': torch.optim.Adam(models['combined_model'].networkPI.parameters(), **opt_params["PI"]),
                'P0': torch.optim.Adam(models['combined_model'].networkP0.parameters(), **opt_params["P0"]),
                'Q': torch.optim.Adam(models['shared_model'].networkQ.parameters(), **opt_params["Q"]),
                'bp0': torch.optim.Adam(models['shared_model'].networkbp0.parameters(), **opt_params["bp0"]),
                'bpI': torch.optim.Adam(models['shared_model'].networkbpI.parameters(), **opt_params["bpI"]),
                'SDF': torch.optim.Adam(models['SDF_model'].parameters(), **opt_params["SDF"]),
                'FC1': torch.optim.Adam(models['FC1_model'].parameters(), **opt_params["FC1"]),
                'FC2': torch.optim.Adam(models['FC2_model'].parameters(), **opt_params["FC2"]),
                'Bari': torch.optim.Adam(models['Bari_model'].parameters(), **opt_params["Bari"]),
                'Barz': torch.optim.Adam(models['Barz_model'].parameters(), **opt_params["Barz"]),
            }
        except: 
            return {
                'PI': torch.optim.Adam(models['combined_model'].networkPI.parameters(), **opt_params["PI"]),
                'P0': torch.optim.Adam(models['combined_model'].networkP0.parameters(), **opt_params["P0"]),
                'Q': torch.optim.Adam(models['shared_model'].networkQ.parameters(), **opt_params["Q"]),
                'bp0': torch.optim.Adam(models['shared_model'].networkbp0.parameters(), **opt_params["bp0"]),
                'bpI': torch.optim.Adam(models['shared_model'].networkbpI.parameters(), **opt_params["bpI"]),
                'SDF': None,
                'FC1': None,
                'FC2': None,
                'Bari': torch.optim.Adam(models['Bari_model'].parameters(), **opt_params["Bari"]),
                'Barz': torch.optim.Adam(models['Barz_model'].parameters(), **opt_params["Barz"]),
            }
            
            

    def _initialize_schedulers(self):
        print("Initializing schedulers...")
        return {
            name: ReduceLROnPlateau(opt, mode='min', factor=0.1, patience=10, verbose=True)
            for name, opt in self.optimizers.items()
        }

    def _initialize_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _model_init(self, model, params):
        if params['initial_type'] == 'initialize':
            for m in model:
                model[m].apply(self._initialize_weights)
            return model

        elif params['initial_type'] == 'load_model':
            model_path = params['model_path']
            for m in model:
                if "SDF_model" in m or "FC" in m:
                    continue
                model[m].load_state_dict(torch.load(model_path[m], map_location=torch.device('cpu')))
            return model

    def _get_model(self):
        print("Generating models...")
        model_params = self.params['model']
        model = {}

        model['shared_model'] = SharedModel(
            model_params['input_sizeQ'],
            model_params['input_sizebp0'],
            model_params['input_sizebpI'],
            model_params['hidden_sizeQ'],
            model_params['hidden_sizebp0'],
            model_params['hidden_sizebpI'],
            model_params['output_size']
        ).to(self.device)

        model['combined_model'] = CombinedModel(
            model_params['input_sizeP0'],
            model_params['input_sizePI'],
            model_params['hidden_sizeP0'],
            model_params['hidden_sizePI'],
            model_params['output_size']
        ).to(self.device)

        model['SDF_model'] = Network1_SDF(
            model_params['input_sizeSDF'],
            model_params['hidden_sizeSDF'],
            model_params['output_sizeSDF']
        ).to(self.device)

        model['FC1_model'] = FC1_network(
            model_params['input_sizeFC1'],
            model_params['hidden_sizeFC1'],
            model_params['output_sizeFC1']
        ).to(self.device)
        
        model['FC2_model'] = FC2_network(
            model_params['input_sizeFC2'],
            model_params['hidden_sizeFC2'],
            model_params['output_sizeFC2']
        ).to(self.device)
        
        
        model['Bari_model'] = Network_Bari(
            model_params['input_sizeBari'],
            model_params['hidden_sizeBari'],
            model_params['output_sizeBari']
        ).to(self.device)

        model['Barz_model'] = Network_Barz(
            model_params['input_sizeBarz'],
            model_params['hidden_sizeBarz'],
            model_params['output_sizeBarz']
        ).to(self.device)

        return self._model_init(model, self.params)

    def save_model(self, model, model_name, epoch):
        path = os.path.join(self.logdir, f"{model_name}_epoch_{epoch}.pth")
        torch.save(model.state_dict(), path)
        print(f"Model {model_name} saved to {path}")
        

