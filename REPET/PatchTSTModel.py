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
from torch import nn
import torch.nn.functional as F

class PatchTSTBlock(nn.Module):
    """
    Transformer encoder block used by PatchTST.

    Input: [batch, number_of_patches, d_model]

    Output: [batch, number_of_patches, d_model]
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, device=None, dtype=None):
        super().__init__()

        self.norm1 = nn.RMSNorm(d_model, device=device, dtype=dtype)
        self.norm2 = nn.RMSNorm(d_model, device=device, dtype=dtype)
        self.attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True, device=device, dtype=dtype)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff, device=device, dtype=dtype),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, device=device, dtype=dtype),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.norm1(x)
        x_attn, _ = self.attention(x_norm, x_norm, x_norm, need_weights=False)
        x = residual + x_attn
        x = x + self.ffn(self.norm2(x))
        return x

class PatchTSTModel(nn.Module):
    """
    PatchTST adapted for instruction-level sequence-to-sequence regression.

    Input: [batch, sequence_length, input_vector_size]

    Output: [batch, rightOffset-leftOffset, label_vector_size]

    Unlike the original PatchTST forecasting formulation, every temporal patch predicts the values for the instructions contained within that patch. Overlapping patches are combined by averaging.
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
        patch_len: int = Constants.DEFAULT_PATCH_LENGTH,
        stride: int = Constants.DEFAULT_STRIDE,
        n_heads: int = Constants.DEFAULT_NB_HEAD,
        d_ff: int = Constants.DEFAULT_FEEDF_DIM,
        dropout: float = Constants.DEFAULT_DROPOUT_RATE,
        floatType: torch.dtype = torch.float32 if Constants.DEFAULT_FLOAT_TYPE == 32 else torch.float64,
        log: Logger = None,
        generator: torch.Generator = None,
        init_weights: bool = True,
        trained_on_log_target: bool = False,
        simple_rule_head: bool = False
    ):
        super().__init__()

        assert 0 <= leftOffset < rightOffset <= nbInstrPerSample

        if patch_len <= 0:
            raise ValueError(f"patch_len must be > 0, got {patch_len}")

        if stride <= 0:
            raise ValueError(f"stride must be > 0, got {stride}")

        if embed_dim % n_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by "f"n_heads ({n_heads}).")

        if d_ff is None:
            d_ff = 4 * embed_dim

        self.log = Logger(writesLog=False) if log is None else log

        self.nbInstrPerSample = nbInstrPerSample
        self.input_vector_size = input_vector_size
        self.label_vector_size = label_vector_size

        self.left_offset = leftOffset
        self.right_offset = rightOffset

        self.input_size = (nbInstrPerSample, input_vector_size)

        self.output_size = (rightOffset - leftOffset, label_vector_size)

        self.model_type = "PatchTST"

        self.generator = generator

        self.trained_on_log_target = trained_on_log_target
        self.simple_rule_head = simple_rule_head

        self.device = device
        self.floatType = floatType

        self.embed_dim = embed_dim
        self.nlayers = nlayers
        self.dropout = dropout

        self.patch_len = patch_len
        self.stride = stride
        self.n_heads = n_heads
        self.d_ff = d_ff

        if self.simple_rule_head:
            self.trapeze_head = PredFromTrapez(
                7,
                7,
                self.nbInstrPerSample - 1,
                device,
                floatType=self.floatType,
                log=self.log,
                is_prediction_head=True,
            )

            if self.label_vector_size != 1:
                self.log.error("Simple-rule head requires label_vector_size == 1.", 1)

            if self.left_offset != 0:
                self.log.error("Simple-rule head requires leftOffset == 0.", 1)

            if self.right_offset != self.nbInstrPerSample - 1:
                self.log.error("Simple-rule head requires rightOffset == sampleSize-1.", 1)

            self.target_speed_index = UV.SELECTED_INPUTS.index(6) if UV.SELECTED_INPUTS is not None else 6

            self.extr_len_index = UV.SELECTED_INPUTS.index(7) if UV.SELECTED_INPUTS is not None else 7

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

        # Input normalization
        self.input_norm = nn.RMSNorm(self.input_vector_size, device=device, dtype=floatType)

        # Patch embedding: each patch contains "patch_len" instructions, each with "input_vector_size" features, therefore a patch has "patch_len * input_vector_size" scalar values
        self.patch_embedding = nn.Linear(patch_len * input_vector_size, embed_dim, device=device, dtype=floatType)

        # Positional embedding
        self.max_patches = 1 + max(0, math.ceil(max(0, nbInstrPerSample - patch_len) / stride))

        self.positional_embedding = nn.Parameter(torch.zeros(1, self.max_patches, embed_dim, device=device, dtype=floatType))

        # Transformer encoder
        self.layers = nn.ModuleList([PatchTSTBlock(d_model=embed_dim, n_heads=n_heads, d_ff=d_ff, dropout=dropout, device=device, dtype=floatType) for _ in range(nlayers)])
        self.final_norm = nn.RMSNorm(embed_dim, device=device, dtype=floatType)

        # Patch decoder: each patch token predicts patch_len instructions.
        self.patch_decoder = nn.Linear(embed_dim, patch_len * label_vector_size, device=device, dtype=floatType)

        if init_weights:
            self.init_weights()

    def __get_patches(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        """
        Convert: [B, L, D]

        into: [B, N, patch_len, D]

        The sequence is right-padded when necessary.
        """

        _, sequence_length, _ = x.shape

        if sequence_length < self.patch_len:
            padding = self.patch_len - sequence_length
        else:
            remainder = (sequence_length - self.patch_len) % self.stride
            if remainder == 0:
                padding = 0
            else:
                padding = self.stride - remainder
        if padding > 0:
            x = F.pad(x, (0, 0, 0, padding), mode="constant", value=0.0)

        padded_length = x.shape[1]
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)

        # unfold: [B, N, D, patch_len], we want: [B, N, patch_len, D]
        patches = patches.permute(0, 1, 3, 2)

        return patches, padded_length

    def __reconstruct_sequence(self, patch_output: torch.Tensor, sequence_length: int) -> torch.Tensor:
        """
        Reconstruct the instruction-level sequence from
        overlapping patch predictions.

        patch_output: [B, N, patch_len, label_vector_size]

        returns: [B, sequence_length, label_vector_size]
        """

        batch_size = patch_output.shape[0]
        n_patches = patch_output.shape[1]

        output = torch.zeros((batch_size, sequence_length, self.label_vector_size), device=patch_output.device, dtype=patch_output.dtype)

        counts = torch.zeros((1, sequence_length, 1), device=patch_output.device, dtype=patch_output.dtype)

        for patch_idx in range(n_patches):
            start = patch_idx * self.stride
            end = start + self.patch_len
            output[:, start:end, :] += (patch_output[:, patch_idx, :, :])
            counts[:, start:end, :] += 1.0

        output = output / counts.clamp_min(1.0)
        return output[:, :sequence_length, :]

    def summary(self) -> None:
        self.log.emptyLines()
        self.log.info("Model's architecture: PatchTST")
        string = f" {'=' * 90}\n\t"
        string += (f"Input shape:                [batch_size, {self.nbInstrPerSample}, {self.input_vector_size}]\n\t")
        string += (f"Output shape:               [batch_size, {self.right_offset - self.left_offset}, {self.label_vector_size}]\n\t")
        string += (f"Embedding dimension:        {self.embed_dim}\n\t")
        string += (f"Patch length:               {self.patch_len}\n\t")
        string += (f"Patch stride:               {self.stride}\n\t")
        string += (f"Attention heads:            {self.n_heads}\n\t")
        string += (f"Feed-forward dimension:     {self.d_ff}\n\t")
        string += (f"Transformer layers:         {self.nlayers}\n\t")
        string += (f"Log-normalization:          {self.trained_on_log_target}\n\t")
        string += (f"Uses trapeze pred head:     {self.simple_rule_head}\n\t")
        string += (f"Total number of parameters: {sum(p.numel() for p in self.parameters())}\n\t")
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
                "nbLayer": self.nlayers,
                "trainedOnLogTarget": self.trained_on_log_target,
                "patchLen": self.patch_len,
                "stride": self.stride,
                "nHeads": self.n_heads,
                "dFF": self.d_ff,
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
        self.nlayers = state_dict["nbLayer"]
        self.trained_on_log_target = state_dict["trainedOnLogTarget"]
        self.patch_len = state_dict["patchLen"]
        self.stride = state_dict["stride"]
        self.n_heads = state_dict["nHeads"]
        self.d_ff = state_dict["dFF"]
        del state_dict["modelType"], state_dict["instrPerSample"], state_dict["inputVectorSize"], state_dict["labelVectorSize"], state_dict["leftOffset"], state_dict["rightOffset"]
        del state_dict["embedDim"], state_dict["nbLayer"], state_dict["patchLen"], state_dict["stride"], state_dict["nHeads"], state_dict["dFF"]
        del state_dict["trainedOnLogTarget"]
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def getFilename(self):
        filename = (f"{self.model_type}_sampleSize-{self.nbInstrPerSample}_iVecSize-{self.input_vector_size}_lVecSize-{self.label_vector_size}_lOffset-{self.left_offset}_rOffset-{self.right_offset}_embedDim-{self.embed_dim}_nbLayer-{self.nlayers}_patchLen-{self.patch_len}_stride-{self.stride}_nHeads-{self.n_heads}_dFF-{self.d_ff}")
        return filename

    def init_weights(self):
        """
        Weight initialization of the PatchTST model
        """
        initrange = math.sqrt(1.0 / self.embed_dim)
        nn.init.zeros_(self.patch_decoder.bias)
        nn.init.uniform_(self.patch_decoder.weight, -initrange, initrange, generator=self.generator)
        nn.init.uniform_(self.patch_embedding.weight, -initrange, initrange, generator=self.generator)
        nn.init.zeros_(self.patch_embedding.bias)
        nn.init.normal_(self.positional_embedding, mean=0.0, std=0.02, generator=self.generator)
        for module in self.modules():
            if isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight, generator=self.generator)
                if module.in_proj_bias is not None:
                    nn.init.zeros_(module.in_proj_bias)
                if module.out_proj.weight is not None:
                    nn.init.xavier_uniform_(module.out_proj.weight, generator=self.generator)
                if module.out_proj.bias is not None:
                    nn.init.zeros_(module.out_proj.bias)
            elif isinstance(module, nn.Linear):
                if module is self.patch_decoder or module is self.patch_embedding:
                    continue
                nn.init.xavier_uniform_(module.weight, generator=self.generator)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """
        Input: [batch, sequence, input_vector_size]
        
        Output: [batch, sequence, label_vector_size]
        """
        if self.simple_rule_head:
            target_speed = src[..., self.target_speed_index].clone().unsqueeze(-1)
            extr_len = src[..., self.extr_len_index].abs().clone().unsqueeze(-1)
            delta_x = src[..., self.delta_x_index].clone().unsqueeze(-1)
            delta_y = src[..., self.delta_y_index].clone().unsqueeze(-1)
            delta_z = src[..., self.delta_z_index].clone().unsqueeze(-1)
            seg_len = src[..., self.seg_len_index].clone().unsqueeze(-1)

        x = self.input_norm(src)

        patches, padded_length = self.__get_patches(x)
        batch_size = patches.shape[0]
        n_patches = patches.shape[1]
        patches = patches.reshape(batch_size, n_patches, self.patch_len * self.input_vector_size)

        x = self.patch_embedding(patches)

        if n_patches > self.max_patches:
            raise RuntimeError(f"Input requires {n_patches} patches, but the model was initialized for at most {self.max_patches} patches.")
        x = x + self.positional_embedding[:, :n_patches, :]

        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)

        patch_output: torch.Tensor = self.patch_decoder(x)
        patch_output = patch_output.reshape(batch_size, n_patches, self.patch_len, self.label_vector_size)

        output = self.__reconstruct_sequence(patch_output, padded_length)
        output = output[:, :self.nbInstrPerSample, :]

        if self.simple_rule_head:
            if self.trained_on_log_target:
                output = (torch.exp(output) - Constants.DEFAULT_LOG_NORM_EPSILON)
            justE = (seg_len < 1e-12).logical_and(delta_x < 1e-12).logical_and(delta_y < 1e-12).logical_and(delta_z < 1e-12)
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
                dim=-1
            )

            return self.trapeze_head(simpleRuleInput)

        return output[:, self.left_offset:self.right_offset, :]

"""
End of file.
"""