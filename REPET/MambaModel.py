"""
WARNING: scripts using the Mamba model require the specific 'mamba_env' conda environment
"""

import sys
from typing import Any, Mapping

try:
    from smallerModels.FixedPredFromTrapez import PredFromTrapez
    import UpdateVectors as UV
except:
    from REPET.smallerModels.FixedPredFromTrapez import PredFromTrapez
    import REPET.UpdateVectors as UV

try:
    from Logger import *
    import Utils
    import Constants
except:
    sys.path.insert(0, "..")
    from Logger import *
    import Utils
    import Constants

import math
import torch
from torch import nn, Tensor

try:
    try:
        from mamba_ssm import Mamba2 as MambaBlock
    except ImportError:
        from mamba_ssm import Mamba as MambaBlock
except ImportError:
    pass


class MambaLayer(nn.Module):
    """
    Pre-norm residual Mamba block.
    """

    def __init__(self, embed_dim: int, *, d_state: int=64, d_conv: int=4, expand: int=2, dropout: float=0.0, device=None, dtype=None):
        super().__init__()

        self.norm1 = nn.RMSNorm(embed_dim, device=device, dtype=dtype)

        self.mamba = MambaBlock(d_model=embed_dim, d_state=d_state, d_conv=d_conv, expand=expand, device=device)

        self.norm2 = nn.RMSNorm(embed_dim, device=device, dtype=dtype)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim, device=device, dtype=dtype),
            nn.Dropout(dropout)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.mamba(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class MambaModel(nn.Module):
    """
    Mamba sequence-to-sequence regression model.

    API-compatible replacement for BiLSTMModel.
    """

    def __init__(
        self,
        nbInstrPerSample: int,
        input_vector_size: int,
        label_vector_size: int,
        leftOffset: int,
        rightOffset: int,
        device: torch.device,
        *,
        embed_dim: int = Constants.DEFAULT_EMBED_DIM,
        nlayers: int = Constants.DEFAULT_LAYER_COUNT,
        dState: int = Constants.DEFAULT_D_STATE,
        dConv: int = Constants.DEFAULT_D_CONV,
        expand: int = Constants.DEFAULT_EXPAND,
        dropout: float = Constants.DEFAULT_DROPOUT_RATE,
        floatType: torch.dtype = (torch.float32 if Constants.DEFAULT_FLOAT_TYPE == 32 else torch.float64),
        log: Logger = None,
        generator: torch.Generator = None,
        init_weights: bool = True,
        trained_on_log_target: bool = False,
        simple_rule_head: bool = False,
    ):
        super().__init__()

        assert 0 <= leftOffset < rightOffset <= nbInstrPerSample
        assert (rightOffset - leftOffset >= nbInstrPerSample - rightOffset + leftOffset)

        self.log = Logger(writesLog=False) if log is None else log

        self.nbInstrPerSample = nbInstrPerSample
        self.input_vector_size = input_vector_size
        self.label_vector_size = label_vector_size

        self.left_offset = leftOffset
        self.right_offset = rightOffset

        self.input_size = (nbInstrPerSample, input_vector_size)

        self.output_size = (rightOffset - leftOffset, label_vector_size)

        self.model_type = "Mamba"

        self.generator = generator
        self.trained_on_log_target = trained_on_log_target
        self.simple_rule_head = simple_rule_head

        self.device = device
        self.floatType = floatType

        self.embed_dim = embed_dim
        self.nlayers = nlayers
        self.d_state = dState
        self.d_conv = dConv
        self.expand = expand
        self.dropout = dropout

        if self.simple_rule_head:

            self.trapeze_head = PredFromTrapez(7, 7, self.nbInstrPerSample - 1, device, floatType=self.floatType, log=self.log, is_prediction_head=True)

            if self.label_vector_size != 1:
                log.error("Simple-rule head requires label_vector_size == 1.", 1)

            if self.left_offset != 0:
                log.error("Simple-rule head requires leftOffset == 0.", 1)

            if self.right_offset != self.nbInstrPerSample - 1:
                log.error("Simple-rule head requires rightOffset == sampleSize-1.", 1)

            self.target_speed_index = (UV.SELECTED_INPUTS.index(6) if UV.SELECTED_INPUTS is not None else 6)

            self.extr_len_index = (UV.SELECTED_INPUTS.index(7) if UV.SELECTED_INPUTS is not None else 7)

            if UV.addDeltaCoordsAndAngle == UV.UPDATING_FUNCTIONS[-1]:
                self.delta_x_index = -5
                self.delta_y_index = -4
                self.delta_z_index = -3
                self.seg_len_index = -2
            else:
                self.log.error("addDeltaCoordsAndAngle must be last update function.", 1)

            self.output_size = (self.right_offset - self.left_offset, Constants.DEFAULT_LABEL_SIZE)

        else:
            self.trapeze_head = None
            self.target_speed_index = None
            self.extr_len_index = None
            self.delta_x_index = None
            self.delta_y_index = None
            self.delta_z_index = None
            self.seg_len_index = None

        ########################################################
        # Backbone
        ########################################################

        self.input_norm = nn.RMSNorm(self.input_vector_size, device=device, dtype=floatType)

        self.input_projection = nn.Linear(self.input_vector_size, embed_dim, device=device, dtype=floatType)

        self.layers = nn.ModuleList(
            [MambaLayer(embed_dim, d_state=dState, d_conv=dConv, expand=expand, dropout=dropout, device=device, dtype=floatType) for _ in range(nlayers)]
        )

        self.final_norm = nn.RMSNorm(embed_dim, device=device, dtype=floatType)

        self.decoder = nn.Linear(embed_dim, self.label_vector_size, device=device, dtype=floatType)

        if init_weights:
            self.init_weights()

    def summary(self) -> None:
        """
        Prints a summary of the model architecture.
        """
        self.log.emptyLines()
        self.log.info("Model architecture: Mamba")

        string = f" {'=' * 90}\n\t"
        string += (
            f"Input shape:                "
            f"[batch_size, {self.nbInstrPerSample}, {self.input_vector_size}]\n\t"
        )
        string += (
            f"Output shape:               "
            f"[batch_size, {self.right_offset-self.left_offset}, "
            f"{self.label_vector_size}]\n\t"
        )
        string += f"Number of layers:           {self.nlayers}\n\t"
        string += f"Embedding dimension:        {self.embed_dim}\n\t"
        string += f"SSM state expansion factor: {self.d_state}\n\t"
        string += f"Local convolution width:    {self.d_conv}\n\t"
        string += f"Block expansion factor:     {self.expand}\n\t"
        string += f"Dropout:                    {self.dropout}\n\t"
        string += f"Log-normalization:          {self.trained_on_log_target}\n\t"
        string += f"Uses trapeze pred head:     {self.simple_rule_head}\n\t"
        string += (
            f"Total number of parameters: "
            f"{sum(p.numel() for p in self.parameters())}\n\t"
        )
        string += f"{'=' * 90}\n"

        self.log.info(string)
        self.log.emptyLines()

    def state_dict(self, *args, **kwargs) -> dict[str, Any]:
        base_dict: dict[str, Any] = super().state_dict(*args, **kwargs)

        base_dict.update(
            {
                "modelType": self.model_type,
                "instrPerSample": self.nbInstrPerSample,
                "inputVectorSize": self.input_vector_size,
                "labelVectorSize": self.label_vector_size,
                "leftOffset": self.left_offset,
                "rightOffset": self.right_offset,
                "embedDim": self.embed_dim,
                "dState": self.d_state,
                "dConv": self.d_conv,
                "expand": self.expand,
                "nbLayer": self.nlayers,
                "trainedOnLogTarget": self.trained_on_log_target,
            }
        )

        return base_dict

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False):
        self.model_type = state_dict["modelType"]
        self.nbInstrPerSample = state_dict["instrPerSample"]
        self.input_vector_size = state_dict["inputVectorSize"]
        self.label_vector_size = state_dict["labelVectorSize"]
        self.left_offset = state_dict["leftOffset"]
        self.right_offset = state_dict["rightOffset"]
        self.embed_dim = state_dict["embedDim"]
        self.d_state = state_dict["dState"]
        self.d_conv = state_dict["dConv"]
        self.expand = state_dict["expand"]
        self.nlayers = state_dict["nbLayer"]
        self.trained_on_log_target = state_dict["trainedOnLogTarget"]

        del state_dict["modelType"], state_dict["instrPerSample"], state_dict["inputVectorSize"], state_dict["labelVectorSize"], state_dict["leftOffset"], state_dict["rightOffset"]
        del state_dict["embedDim"], state_dict["nbLayer"], state_dict["dState"], state_dict["dConv"], state_dict["expand"]
        del state_dict["trainedOnLogTarget"]

        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def getFilename(self):
        filename = f"{self.model_type}_sampleSize-{self.nbInstrPerSample}_iVecSize-{self.input_vector_size}_lVecSize-{self.label_vector_size}_lOffset-{self.left_offset}_rOffset-{self.right_offset}_embedDim-{self.embed_dim}_nbLayer-{self.nlayers}_dState-{self.d_state}_dConv-{self.d_conv}_expand-{self.expand}"
        return filename

    def init_weights(self):

        initrange = math.sqrt(1.0 / self.embed_dim)

        nn.init.zeros_(self.decoder.bias)
        nn.init.uniform_(self.decoder.weight, -initrange, initrange, generator=self.generator)

        nn.init.uniform_(self.input_projection.weight, -initrange, initrange, generator=self.generator)

        nn.init.zeros_(self.input_projection.bias)

        for module in self.modules():

            if isinstance(module, nn.Linear):

                if module is self.decoder:
                    continue

                if module is self.input_projection:
                    continue

                nn.init.xavier_uniform_(module.weight, generator=self.generator)

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, src: Tensor) -> Tensor:
        """
        Input:
            [batch, sequence, input_vector_size]

        Output:
            [batch, sequence, label_vector_size]
        """

        if self.simple_rule_head:
            target_speed = (src[..., self.target_speed_index].clone().unsqueeze(-1))
            extr_len = (src[..., self.extr_len_index].abs().clone().unsqueeze(-1))
            delta_x = (src[..., self.delta_x_index].clone().unsqueeze(-1))
            delta_y = (src[..., self.delta_y_index].clone().unsqueeze(-1))
            delta_z = (src[..., self.delta_z_index].clone().unsqueeze(-1))
            seg_len = (src[..., self.seg_len_index].clone().unsqueeze(-1))

        # Normalize each instruction independently
        x = self.input_norm(src)

        # Embed into the Mamba dimension
        x = self.input_projection(x)

        # Mamba backbone

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)

        output = self.decoder(x)

        if self.simple_rule_head:

            if self.trained_on_log_target:
                output = (torch.exp(output) - Constants.DEFAULT_LOG_NORM_EPSILON)

            justE = ((seg_len < 1e-12).logical_and(delta_x < 1e-12).logical_and(delta_y < 1e-12).logical_and(delta_z < 1e-12))

            b_idx, t_idx, _ = justE.nonzero(as_tuple=True)

            seg_len[b_idx, t_idx, :] = extr_len[b_idx, t_idx, :]

            simpleRuleInput = torch.cat(
                (
                    target_speed[:, :-1],
                    output[:, :-1],
                    output[:, 1:],
                    delta_x[:, :-1],
                    delta_y[:, :-1],
                    delta_z[:, :-1],
                    seg_len[:, :-1],
                ),
                dim=-1,
            )

            return self.trapeze_head(simpleRuleInput)

        return output[:, self.left_offset:self.right_offset, :]