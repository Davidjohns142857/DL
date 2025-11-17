import torch
from enum import Enum
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
class Config:
    # Panel A: Preferences
    BETA = 0.942  # Subjective discount factor
    PSI = 2       # Elasticity of intertemporal substitution
    GAMMA = 4   # Risk aversion

    # Panel B: Technology
    G = 1.14           # Size of growth options
    ALPHA = 0.2        # Relative size of entrants
    DELTA = 0.02       # Maintenance investment rate
    RHO_X = 0.95       # Persistence of aggregate shock
    SIGMA_X = 0.012    # Volatility of aggregate shock
    RHO_Z = 0.90       # Persistence of idiosyncratic shock
    SIGMA_Z = 0.36    # Volatility of idiosyncratic shock
    XBAR = - 2
    ZBAR = 0

    # Resource cost of default
    CHI = lambda x: torch.where(x < 0, torch.tensor(1.0, dtype=x.dtype), torch.tensor(0.0, dtype=x.dtype))

    # Panel C: Institutions
    TAU = 0.2          # Effective corporate tax rate
    PHI = 0.4        # Bankruptcy cost
    KAPPA_E = 0.025    # Equity issuance cost
    KAPPA_B = 0.004    # Bond issuance cost
    ZETA = 0.03       # Bond refinancing probability

    # SDF

    SIGMA = 2
    KAPPA = (1 - GAMMA)/(1 - 1/SIGMA)

    # ==================== DEQN Method Parameters ====================
    # 离散化状态数量
    NUM_X_STATES = 5      # 总量冲击x的离散状态数
    NUM_Z_STATES = 7      # 特质冲击z的离散状态数
    NUM_I_STATES = 10     # 投资成本i的离散状态数
    # 注意: η已经是Bernoulli(ZETA)，无需额外离散化

    # 联合冲击空间维度
    NUM_JOINT_STATES = NUM_X_STATES * NUM_Z_STATES * NUM_I_STATES * 2  # J = N_x × N_z × N_i × 2

    # 转移矩阵和状态网格将在运行时通过discretization.py计算
    # 这些将被存储为DiscreteStateSpace对象
    X_STATE_SPACE = None  # 将在初始化时填充
    Z_STATE_SPACE = None  # 将在初始化时填充
    I_STATES = None       # 投资离散点
    I_PROBS = None        # 投资概率

    # DEQN训练配置
    USE_DEQN = False      # 开关：True使用DEQN方法，False使用AiO方法
    DEQN_VECTORIZED = True  # 是否使用向量化计算期望（推荐True）

    # Columns Enum
    class ColumnsM(Enum):
        x = 0
        LnK = 1
        Hatc = 2
    
    class ColumnsFirms(Enum):
        b = 0
        z = 1
        ETA = 2
        i = 3
        x = 4
        Hatc = 5
        LnK = 6
    
    class InputsFPVar(Enum):
        b = 0
        z = 1
        ETA = 2
        x = 3
        Hatcf = 4
        LnKf = 5
    
    class ColumnsCom(Enum):
        z = 0
        ETA = 1
        i = 2
        i_PRIME = 3
        K = 4
        b = 5
        x = 6
        x_1 = 7
        Hatc_1 = 8
        LnK_1 = 9
        ENTRY_MARK = 10
        Hatcf = 11
        LnKF = 12
        Q = 13
        P0 = 14
        PI = 15
        bp0 = 16
        bpI = 17
        BAR_i = 18
        BAR_z = 19
        PHAT = 20 
        P = 21
        PI_VAL = 22
        bp = 23
        Q_PRIME = 24
        P_BAR_I = 25
        Y = 26
        PHI = 27
        I = 28
        b_m1 = 29
        b_m2 = 30
    
    class MarketColumns(Enum):
        x = 0
        x_1 = 1
        Hatc_1 = 2
        LnK_1 = 3
        Hatcf = 4
        LnKF = 5
        Hatc = 6
        LnK = 7
        b_m1 = 8
        b_m2 = 9
    
    class Tasks(Enum):
        Q = 0
        P0 = 1
        PI = 2
    
    class FCMODEL(Enum):
        x = 0
        x_1 = 1
        Hatc_1 = 2
        LnK_1 = 3
        b_m1 = 4
        b_m2 = 5
        
    class SDFMODEL(Enum):
        x = 0
        Hatcf = 1
        LnKF = 2
        
    class SIMMODEL(Enum):
        b = 0
        z = 1
        ETA = 2
        i = 3
        x = 4
        Hatcf = 5
        LnKF = 6
        
    class PolicyMODEL(Enum):
        b = 0
        z = 1
        ETA = 2
        x = 3
        Hatcf = 4
        LnKF = 5
    
    @staticmethod
    def company_market_var():
        return [Config.ColumnsCom[item.name].value for item in Config.FCMODEL]
    def market_company_var():
        return [Config.MarketColumns[item.name].value for item in Config.FCMODEL]
    def sim_model_input_var():
        return [Config.ColumnsCom[item.name].value for item in Config.SIMMODEL]
    def sdf_model_input_var():
        return [Config.ColumnsCom[item.name].value for item in Config.SDFMODEL]
    def policy_model_input_var():
        return [Config.SIMMODEL[item.name].value for item in Config.PolicyMODEL]


    Q_model_input_var = [
        ColumnsCom.z.value, 
        ColumnsCom.ETA.value, 
        ColumnsCom.i.value
    ]
    
    com_update_var = [
         ColumnsCom.Q.value,
         ColumnsCom.P0.value, 
         ColumnsCom.PI.value, 
         ColumnsCom.bp0.value, 
         ColumnsCom.bpI.value, 
         ColumnsCom.BAR_i.value, 
         ColumnsCom.BAR_z.value, 
         ColumnsCom.PHAT.value, 
         ColumnsCom.P.value,
         ColumnsCom.PI_VAL.value,
         ColumnsCom.bp.value,
         ColumnsCom.Q_PRIME.value, 
         ColumnsCom.K.value, 
         ColumnsCom.Y.value, 
         ColumnsCom.PHI.value, 
         ColumnsCom.I.value
    ]

    # Thresholds and device settings
    i_threshold = 0.15
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    simulated_i = torch.rand(20, device=DEVICE) * i_threshold
    
    INITIALCOMNUM = 200
    NEWENTRANTS = 10
    
    PBOUNDARY = 10
    
    sdf_cal_params = {
        # 资本积累方程参数
        'eta0': 0.01,
        'eta1': 0.5,
        'eta2': 0.2,
        'eta3': 0.2,
        'mu_k': 0,
        'sigma_k' : 1,
        
        # 消费增长方程参数
        'alpha0': 0.005,
        'alpha1': 0.4,
        'alpha2': 0.3,
        'alpha3': 0.2,
        'mu_c': 0,
        'sigma_c' : 1,
        
        # 外生状态变量参数
        'rho_x': 0.95,
        'sigma_x': 0.012,
        'x_bar': -3.6,
        
        # 递归效用参数
        'beta': 0.994,
        'sigma': 2,
        'kappa': -18,  # 通常为负值
        'gamma': 10,
        
        # 网格参数
        'nx': 1000,
        'nc': 1000,
        'nv': 200,
        'x_min': -6,
        'x_max': 6,
        'c_min': -6,
        'c_max': 6
    }
    
    Frobenius_params = {
            # 偏好参数
            'beta': BETA,
            'gamma': GAMMA,
            'psi': PSI,
            
            # 模型系数 (示例值)
            'alpha_coeff': [0.1, 0.1, 0.8, 0.05, 0.02, 0.01],  # [α0, α1, α2, α3, α4, α5]，分别对应 [1, x, c, x', x'x, x'c]
            'eta_coeff': [0.02, 0.05, 0.1],  # [η0, η1, η2]对应[1, x, c]
            
            # 外生过程参数
            'rho_x': RHO_X,
            'x_bar': XBAR,
            'sigma_x': SIGMA_X,
            
            # 网格参数
            'nx': 15,
            'nc': 15,
            'x_min': -5,
            'x_max': -1,
            'c_min': -4,
            'c_max': -1,
            
            # 数值参数
            'nv': 11,
            'max_iter': 400,
            'tol': 1e-4
        }
    
    MAXHATCGrowth = 10
    MINHATCGrowth = 0.1
    MAXCOMPANYNUM = 300
    MINCOMPANYNUM = 30
    MAXNOBANKRUPTCY = 100
    
    GAMMA_Shape = 3.0
    GAMMA_Scale = 2.0
    
    # Distribution parameters of b
    RightSide = 5.0



    @classmethod
    def initialize_deqn_state_spaces(cls):
        """
        初始化DEQN方法所需的离散状态空间
        需要在训练开始前调用一次
        """
        import sys
        import os
        # 确保可以导入src模块
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
        from src.common.discretization import rouwenhorst, discretize_uniform, DiscreteStateSpace

        # 离散化总量冲击 x
        x_states, x_transition = rouwenhorst(
            rho=cls.RHO_X,
            sigma=cls.SIGMA_X,
            n=cls.NUM_X_STATES,
            mu=cls.XBAR
        )
        cls.X_STATE_SPACE = DiscreteStateSpace(x_states, x_transition, "aggregate_shock_x")

        # 离散化特质冲击 z
        z_states, z_transition = rouwenhorst(
            rho=cls.RHO_Z,
            sigma=cls.SIGMA_Z,
            n=cls.NUM_Z_STATES,
            mu=cls.ZBAR
        )
        cls.Z_STATE_SPACE = DiscreteStateSpace(z_states, z_transition, "idiosyncratic_shock_z")

        # 离散化投资成本 i
        cls.I_STATES, cls.I_PROBS = discretize_uniform(0.0, cls.i_threshold, cls.NUM_I_STATES)

        print(f"[DEQN] Initialized discrete state spaces:")
        print(f"  X: {cls.NUM_X_STATES} states, range [{x_states.min():.3f}, {x_states.max():.3f}]")
        print(f"  Z: {cls.NUM_Z_STATES} states, range [{z_states.min():.3f}, {z_states.max():.3f}]")
        print(f"  I: {cls.NUM_I_STATES} states, range [{cls.I_STATES.min():.3f}, {cls.I_STATES.max():.3f}]")
        print(f"  Total joint states (J): {cls.NUM_JOINT_STATES}")

        return cls.X_STATE_SPACE, cls.Z_STATE_SPACE


if __name__ == "__main__":
    cst = Config()
    print(cst.company_market_var())

    # 测试DEQN初始化
    print("\n=== Testing DEQN Initialization ===")
    Config.initialize_deqn_state_spaces()