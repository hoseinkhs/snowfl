from .cifar_nets import Net_Cifar_CNN, Net_Cifar_Resnet18
from .weight_net import BNNet, ClampLRNet
from .office_nets import Net_Office_AlexNet, Net_Office_Simple, Net_Resnet18
from .commands_nets import Net_Commands_Resnet18
from .accumulator_nets import Ree, NormAndLinear, Linear
from .reefl_vit import reefl_vit_template
try:
    from .reefl_vim import reefl_vim_template
except ImportError:
    reefl_vim_template = None
from .resnet_exit_template import exit_resnet_template
from .reefl_resnet_template import reefl_resnet_template
from .shakespeare_gru_exit import GRUEarlyExitLM, exit_shakespeare_gru
from .reefl_gru_template import ReeFLGRUEarlyExit, reefl_gru_template
