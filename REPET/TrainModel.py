"""
Author: Niels Cobat
"""

import sys
try:
    import Logger
    import Utils
    import Constants
except:
    sys.path.insert(0,"..")
    import Logger
    import Utils
    import Constants
log = Logger.Logger(writesLog=False, verbose_level=0, prints_thread_id=False)
import VectorDataset as vd
import UpdateVectors as UV
from TransformerModel import *
from BiLSTMModel import *
from MambaModel import *
from iTransformerModel import *
from PatchTSTModel import *
from smallerModels.LinearRegression import *
from smallerModels.constantMeanPrediction import *
from smallerModels.FixedPredFromTrapez import *

import torch
import os
import time
import argparse
import psutil
from inspect import isfunction
from math import isnan
from torch import nn, Tensor
import torch.utils.data as td

__UV_functions = {name: obj for name, obj in UV.__dict__.items() if isfunction(obj) and not name.startswith("__") and not name == "validateUpdatedVectors"}

def arguments(parser: argparse.ArgumentParser) -> None:
    """
    Argument definitions
    """
    # Dataset arguments
    dataset_path = parser.add_argument_group(title="Dataset paths")
    dataset_path.add_argument("--train", dest="train_dataset", type=str, required=True, metavar="PATH", help="path to the dataset to use for training")
    dataset_path.add_argument("--valid", dest="valid_dataset", type=str, required=False, default=None, metavar="PATH", help="optional path to the dataset to use for validation. If not provided, 20%% of the train dataset will be used as validation")
    dataset_path.add_argument("--test", dest="test_dataset", type=str, required=False, default=None, metavar="PATH", help=f"optional path to the dataset to use for testing. If not provided, no testing will be performed")

    # Global flags
    global_flags = parser.add_argument_group("Generic flags")
    global_flags.add_argument('-v', '--verbose', required=False, action='count', default=0, help=f"verbose level argument, if none specified, verbose level is 0, adds one to the latter for each time this argument is specified")
    global_flags.add_argument('-q', '--quiet', required=False, action='count', default=0, help=f"quiet level argument, if none specified, verbose level is 0, subtracts one to the latter for each time this argument is specified")
    global_flags.add_argument('-w', '--trained-model', dest="pretrained_model_path", required=False, default=None, metavar="PATH", type=str, help=f"path to a pre-trained model save (pytorch PT file). If provided, all other architecture flags will be ignored")
    global_flags.add_argument('--file-name', dest="forced_file_name", default=None, required=False, type=str, metavar="STR", help=f"use  this flag to replace the automatic file naming with whatever you want")
    global_flags.add_argument('--model-folder', dest="model_folder", required=False, default=Constants.DEFAULT_MODEL_FOLDER, metavar="PATH", type=str, help=f"folder to store the trained model to, default is {Constants.DEFAULT_MODEL_FOLDER}, \"None\" if you do not want to save the model")
    global_flags.add_argument('--loss-folder', dest="loss_folder", required=False, default=Constants.DEFAULT_LOSS_FOLDER, metavar="PATH", type=str, help=f"folder to store the loss CSV file to, default is {Constants.DEFAULT_LOSS_FOLDER}, \"None\" if you do not want to save the loss CSV file")
    global_flags.add_argument('--random-seed', dest="random_seed", required=False, type=int, default=Constants.RANDOM_SEED, metavar="INT", help=f"random generator seed, default is {Constants.RANDOM_SEED}")

    # Training hyper-parameters
    train_hyperparameters = parser.add_argument_group(title="(Optional) Training hyper-parameters")
    train_hyperparameters.add_argument("-b", "--batch-size", dest="batch_size", required=False, metavar="INT", default=Constants.DEFAULT_BATCH_SIZE, type=int, help=f"training batch size, default is {Constants.DEFAULT_BATCH_SIZE}")
    train_hyperparameters.add_argument("-e", "--nb-epoch", dest="nb_epoch", required=False, metavar="INT", default=Constants.DEFAULT_NB_EPOCH, type=int, help=f"training numer of epochs, default is {Constants.DEFAULT_NB_EPOCH}")
    train_hyperparameters.add_argument("-s", "--stop-cond", dest="stop_condition", required=False, metavar="INT", default=Constants.DEFAULT_STOP_CONDITION, type=int, help=f"training stop condition, default is {Constants.DEFAULT_STOP_CONDITION}, if there is no validation loss decrease for this number of epochs, training is stopped")
    train_hyperparameters.add_argument("-l", "--learning-rate", dest="learning_rate", required=False, metavar="FLOAT", default=Constants.DEFAULT_LEARNING_RATE, type=float, help=f"training numer of epochs, default is {Constants.DEFAULT_LEARNING_RATE}")

    # Loss function arguments
    loss_function_args = parser.add_argument_group(title="(Optional) Loss function flags")
    loss_function_args.add_argument("--loss-type", dest="loss_type", required=False, type=str, choices=['mse', 'logcosh', 'huber', 'smape'], default=Constants.DEFAULT_LOSS_TYPE, help=f"loss function type, default value is {Constants.DEFAULT_LOSS_TYPE}")
    loss_function_args.add_argument('--target-log', dest="loss_log_norm", required=False, default=Constants.DEFAULT_LOSS_LOG_NORM, action="store_true", help=f"add this flag to change the prediction target to the log-transformation of the actual labels, automatically instructs the trained prediction models to apply the opposite transformation for inference")
    loss_function_args.add_argument('--log-epsilon', dest="log_epsilon", required=False, type=float, default=Constants.DEFAULT_LOG_NORM_EPSILON, help=f"(only usefull when the flag '--target-log' is given) log-transformation epsilon, so that `target = log(label + epsilon)`, default is {Constants.DEFAULT_LOG_NORM_EPSILON}")
    loss_function_args.add_argument('--kendall-loss', dest="loss_kendall", required=False, default=Constants.DEFAULT_KENDALL_MULTI_TASK, action="store_true", help=f"(only usefull when training for several targets per instruction) add this flag to use the multi-task uncertainty loss weighting used in the paper: Kendall et al. 'Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics', 2017")
    loss_function_args.add_argument('--task-alpha', dest="task_alpha", required=False, default=Constants.DEFAULT_LOSS_EPOCH_ALPHA, metavar="FLOAT", type=float, help=f"(only usefull when training for several targets per instruction) task epoch weighting alpha factor. When set to 0 (default), will have no impact on the training, otherwise the task loss value is defined as `taskLoss * (1 +- alpha * (1 - exp(-beta * numEpoch)))`, the +- being + for the first task (often the instruction total duration), and - for other tasks")
    loss_function_args.add_argument('--task-beta', dest="task_beta", required=False, default=Constants.DEFAULT_LOSS_EPOCH_BETA, metavar="FLOAT", type=float, help=f"(only usefull when training for several targets per instruction) task epoch weighting beta factor. See `--task-alpha` for more information")

    # Just start velocity specific loss function flags
    svo_loss_flags = parser.add_argument_group(title="(Optional) Specific flags for the special start velocity MSE loss function", description="When the model is trained solely to predict the instruction start velocity, and the input instruction vectors contain at least the target speed, extrusion length, segment length, and axes delta variation, the loss function automatically switches to a special MSE-based loss function, with four additional constraints. The following four flags control the weights of those loss constraints, so that the final loss function is: `MSE(target, prediction) + lambda1 * constraint1 + lambda2 * constraint2 + lambda3 * constraint3 + lambda4 * constraint4`")
    svo_loss_flags.add_argument('-lambda-one', dest="lambda_1", required=False, default=Constants.STARTVELLOSS_LAMBDA1, metavar="FLOAT", type=float, help=f"first constraint weight. The first constraint punishes negative predictions: `constraint1 = ReLU(- prediction)`")
    svo_loss_flags.add_argument('-lambda-two', dest="lambda_2", required=False, default=Constants.STARTVELLOSS_LAMBDA2, metavar="FLOAT", type=float, help=f"second constraint weight. The second constraint punishes predictions above target speed: `constraint2 = ReLU(prediction - targetSpeed)`")
    svo_loss_flags.add_argument('-lambda-three', dest="lambda_3", required=False, default=Constants.STARTVELLOSS_LAMBDA3, metavar="FLOAT", type=float, help=f"third constraint weight. The third constraint punishes values so low that even if fully accelating it would be impossible to reach the end speed: `constraint3 = ReLU(nextPrediction - prediction - acceleration * segmentLength)`")
    svo_loss_flags.add_argument('-lambda-four', dest="lambda_4", required=False, default=Constants.STARTVELLOSS_LAMBDA4, metavar="FLOAT", type=float, help=f"fourth constraint weight. The fourth constraint punishes values so high that even if fully decelerating it would be impossible to reach the end speed: `constraint4 = ReLU(prediction - nextPrediction - deceleration * segmentLength)`")

    # Vector update flags
    vector_update_flags = parser.add_argument_group(title="(Optional) Vector updating flags")
    vector_update_flags.add_argument('--selected-inputs', dest="selected_inputs", default=UV.SELECTED_INPUTS, required=False, metavar="INT", nargs='+', type=int, help=f"list of input instruction vectors value indexes to retain, if set to -1, will keep all values. Base input vectors contain: start X (in mm, index 0), start Y (in mm, index 1), start Z (in mm, index 2), end X (in mm, index 3), end Y (in mm, index 4), end Z (in mm, index 5), target speed (in mm/min, index 6), extrusion distance (in mm, index 7), segment type (as a bitfield, index 8). Default value is: {UV.SELECTED_INPUTS if UV.SELECTED_INPUTS is not None else -1}")
    vector_update_flags.add_argument('--selected-labels', dest="selected_labels", default=UV.SELECTED_LABELS, required=False, metavar="INT", nargs='+', type=int, help=f"list of label instruction vectors value indexes to retain, if set to -1, will keep all values. Base label vectors contain: total duration (in s, index 0), start velocity (in mm/s, index 1), cruise velocity (in mm/s, index 2), end velocity (in mm/s, index 3), acceleration duration (in s, index 4), cruise duration (in s, index 5), deceleration duration (in s, index 6). Default value is: {UV.SELECTED_LABELS if UV.SELECTED_LABELS is not None else -1}")
    vector_update_flags.add_argument('--updating-functions', dest="updating_functions", default=[f.__name__ for f in UV.UPDATING_FUNCTIONS], required=False, metavar="STR", nargs='+', type=str, help=f"list of updating vector functions to use among those available in `UpdateVectors.py`: {', '.join(__UV_functions.keys())}. Default value is: {', '.join([f'`{f.__name__}`' for f in UV.UPDATING_FUNCTIONS])}. Set to -1 for no updating functions")

    # Prediction models global arguments
    models_arguments = parser.add_argument_group(title="(Optional) Prediction models global flags")
    __model_list = [
            'Transformer',
            'BiLSTM',
            'Mamba',
            'PatchTST',
            'iTransformer',
            'LinearRegression',
            'ConstantMean',
            'FromTrapez'
        ] #'Convolution', 'FCC', 'SimpleRule'
    models_arguments.add_argument('-m', '--model-type', dest="model_type", required=False, type=str, choices=__model_list, default='Transformer', help=f"prediction model architecture, default is 'Transformer'")
    models_arguments.add_argument('-i', '--sequence-length', dest="seq_len", required=False, default=Constants.DEFAULT_SAMPLE_SIZE, metavar="INT", type=int, help=f"number of instructions per input model sample, default value is {Constants.DEFAULT_SAMPLE_SIZE}")
    models_arguments.add_argument('--lo', '--left-offset', dest="left_offset", required=False, default=Constants.DEFAULT_LEFT_OFFSET, metavar="INT", type=int, help=f"model output prediction window's left offset, default value is {Constants.DEFAULT_LEFT_OFFSET}")
    models_arguments.add_argument('--ro', '--right-offset', dest="right_offset", required=False, default=Constants.DEFAULT_RIGHT_OFFSET, metavar="INT", type=int, help=f"model output prediction window's right offset, default value is {Constants.DEFAULT_RIGHT_OFFSET}")
    models_arguments.add_argument("-d", "--dropout", dest="dropout", required=False, metavar="FLOAT", default=Constants.DEFAULT_DROPOUT_RATE, type=int, help=f"prediction model dropout rate, default is {Constants.DEFAULT_DROPOUT_RATE}")

    # Transformer, bi-lstm, mamba, patchtst common architecture flags
    tbmpi_specific_flags = parser.add_argument_group(title="(Optional) Common architecture flags for Transformers, bi-LSTM, Mamba, PatchTST, and iTransformer")
    tbmpi_specific_flags.add_argument('--nb-layers', dest="nb_layers", required=False, default=Constants.DEFAULT_LAYER_COUNT, metavar="INT", type=int, help=f"prediction model number of layer, default value is {Constants.DEFAULT_LAYER_COUNT}")
    tbmpi_specific_flags.add_argument('--embed-dim', '--hidden-size', dest="embed_dim", required=False, default=Constants.DEFAULT_EMBED_DIM, metavar="INT", type=int, help=f"embedding dimension for Transformer PatchTST and iTransformer, or hidden size for BiLSTM and Mamba, default value is {Constants.DEFAULT_EMBED_DIM}")

    # Transformer, Mamba, PatchTST, iTransformer specific flags
    tpi_specific_flags = parser.add_argument_group(title="(Optional) Specific architecture flags for Transformers, PatchTST, and iTransformer")
    tpi_specific_flags.add_argument('--attention-heads', dest="nb_attention_heads", required=False, default=Constants.DEFAULT_NB_HEAD, metavar="INT", type=int, help=f"number of attention heads, default value is {Constants.DEFAULT_NB_HEAD}")
    tpi_specific_flags.add_argument('--feed-forward-dim', dest="feed_forward_dim", required=False, default=Constants.DEFAULT_FEEDF_DIM, metavar="INT", type=int, help=f"feed-forward layers dimension, default value is {Constants.DEFAULT_FEEDF_DIM}")

    # Mamba specific flags
    mamba_specific_flags = parser.add_argument_group(title="(Optional) Specific architecture flags for the Mamba model")
    mamba_specific_flags.add_argument('--d-state', dest="d_state", required=False, default=Constants.DEFAULT_D_STATE, metavar="INT", type=int, help=f"SSM state expansion factor, default value is {Constants.DEFAULT_D_STATE}")
    mamba_specific_flags.add_argument('--d-conv', dest="d_conv", required=False, default=Constants.DEFAULT_D_CONV, metavar="INT", type=int, help=f"local convolution width, default value is {Constants.DEFAULT_D_CONV}")
    mamba_specific_flags.add_argument('--expand', dest="expand", required=False, default=Constants.DEFAULT_EXPAND, metavar="INT", type=int, help=f"block expansion factor default value is {Constants.DEFAULT_EXPAND}")

    # PatchTST specific flags
    patchtst_specific_flags = parser.add_argument_group(title="(Optional) Specfic architecture flags for the PatchTST model")
    patchtst_specific_flags.add_argument('--patch-length', dest="patch_length", required=False, default=Constants.DEFAULT_PATCH_LENGTH, metavar="INT", type=int, help=f"patch length, default value is {Constants.DEFAULT_PATCH_LENGTH}")
    patchtst_specific_flags.add_argument('--stride', dest="stride", required=False, default=Constants.DEFAULT_STRIDE, metavar="INT", type=int, help=f"patch stride, default value is {Constants.DEFAULT_STRIDE}")

    # Linear regression specific flags
    linreg_specific_flags = parser.add_argument_group(title="(Optional) Specific architecture flags for the Linear regression model")
    linreg_specific_flags.add_argument('--hidden-sizes', dest="linear_hidden_sizes", required=False, default=Constants.DEFAULT_FCC_LAYERS, metavar="INT", nargs='+', type=int, help=f"hidden layer sizes, in order. Last value of the list must be equal to the label vector size (depending on the vector updates). Default is {Constants.DEFAULT_FCC_LAYERS}")

@DeprecationWarning
def __arguments(parser: argparse.ArgumentParser) -> None:    
    parser.add_argument('-k', required=False, default=Constants.DEFAULT_KERNELS, metavar="kernel_lengths", nargs='+', type=int,\
                    help=f"Convolution model kernels' lengths (list), in order, output size will depend on these values. Default is {Constants.DEFAULT_KERNELS}, \
list length must match with 'convs_channels'")
    parser.add_argument('-c', required=False, default=Constants.DEFAULT_CHANNELS, metavar="convs_channels", nargs='+', type=int,\
                    help=f"Convolution model layers' channels (list), in order, last value of the list must be {UV.TRUE_LABEL_VECTOR_SIZE} (or the \
updated value, based on the dataset masked inputs/labels, and updated vectors (see VectorDataset.py)). Default is {Constants.DEFAULT_CHANNELS}, list \
length must match with 'kernel_lengths'")
    parser.add_argument('-s', required=False, default=Constants.DEFAULT_FCC_SUBWINDOW, metavar="sub_window_size", type=int, \
                    help=f"FCC model prediction sub-window size, default value is {Constants.DEFAULT_FCC_SUBWINDOW}")
    parser.add_argument('-p', required=False, default=Constants.DEFAULT_FCC_PREDICTED_INSTR, metavar="predicted_instr", type=int, \
                    help=f"FCC model predicted instruction among the sub-window, default value is {Constants.DEFAULT_FCC_PREDICTED_INSTR}th instr. \
Must be within [0; sub_window_size[")
    parser.add_argument('-l', required=False, default=Constants.DEFAULT_FCC_LAYERS, metavar="layer_sizes", nargs='+', type=int,\
                    help=f"FCC model layers' sizes (list), or the linear regression model hidden layer sizes, in order. For FCC model, last value of the list must be {UV.TRUE_LABEL_VECTOR_SIZE}. Also for the FCC model, first value must be equal to the number of FCC subwindow size times instr. input vector size. Default is {Constants.DEFAULT_FCC_LAYERS}")

def parse(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """
    Script arguments parser, checks for the integrity of all given parameters.
    """
    args = parser.parse_args()
    log.info(f"Parsing arguments: {args}")

    # Paths validation
    if not os.path.isdir(args.train_dataset):
        log.error(f"The given training dataset path does not exist: {args.train_dataset}", 1)
    if args.valid_dataset is not None and (not os.path.isdir(args.valid_dataset)):
        log.error(f"The given validation dataset path does not exist: {args.valid_dataset}", 1)
    if args.test_dataset is not None and args.test_dataset != "FromTrain" and (not os.path.isdir(args.test_dataset)):
        log.error(f"The given testing dataset path does not exist: {args.test_dataset}", 1)
    if not os.path.isdir(args.model_folder) and not args.model_folder == "None":
        try:
            os.makedirs(args.model_folder, exist_ok=True)
        except BaseException as e:
            log.error(f"Could not create requested output model folder at '{args.model_folder}'", 1, e)
    if not os.path.isdir(args.loss_folder):
        try:
            os.makedirs(args.loss_folder, exist_ok=True)
        except BaseException as e:
            log.error(f"Could not create requested output loss folder at '{args.loss_folder}'", 1, e)
    if args.pretrained_model_path is not None and (not os.path.isfile(args.pretrained_model_path)):
        log.error(f"Could not find the given pre-trained model file path: {args.pretrained_model_path}", 1)

    # Hyperparameters validation
    if args.batch_size < 1:
        log.error(f"The batch size must be strictly superior to zero, but got: {args.batch_size}", 1)
    if args.nb_epoch < 1:
        log.error(f"The number of epoch must be strictly superior to zero, but got: {args.nb_epoch}", 1)
    if args.stop_condition < 1:
        log.error(f"The stop condition must be strictly superior to zero, but got: {args.stop_condition}", 1)
    if args.learning_rate <= 0:
        log.error(f"The learning rate must be strictly positive, but got: {args.learning_rate}", 1)

    # Loss flags validation
    if args.log_epsilon < 0:
        log.error(f"The log-transformation epsilon must be positive, but got: {args.log_epsilon}", 1)
    if args.task_alpha < 0:
        log.error(f"The task weighting alpha factor must be positive, but got: {args.task_alpha}", 1)
    if args.task_beta < 0:
        log.error(f"The task weighting beta factor must be positive, but got: {args.task_beta}", 1)
    if args.lambda_1 < 0:
        log.error(f"The start velocity special loss first lambda factor must be positive, but got: {args.lambda_1}", 1)
    if args.lambda_2 < 0:
        log.error(f"The start velocity special loss second lambda factor must be positive, but got: {args.lambda_2}", 1)
    if args.lambda_3 < 0:
        log.error(f"The start velocity special loss third lambda factor must be positive, but got: {args.lambda_3}", 1)
    if args.lambda_4 < 0:
        log.error(f"The start velocity special loss fourth lambda factor must be positive, but got: {args.lambda_4}", 1)

    # Skip architecture and vector update flags if a pre-trained model is parsed instead
    if args.pretrained_model_path is not None:
        return args

    # Vector updating flags validation
    if not (len(args.selected_inputs) == 1 and args.selected_inputs[0] == -1):
        UV.SELECTED_INPUTS = args.selected_inputs
    elif len(args.selected_inputs) == 1 and args.selected_inputs[0] == -1:
        UV.SELECTED_INPUTS = None
    if not (len(args.selected_labels) == 1 and args.selected_labels[0] == -1):
        UV.SELECTED_LABELS = args.selected_labels
    elif len(args.selected_labels) == 1 and args.selected_labels[0] == -1:
        UV.SELECTED_LABELS = None
    if not (len(args.updating_functions) == 1 and args.updating_functions[0] == -1):
        args.updating_functions = [__UV_functions[name] for name in args.updating_functions]
        UV.UPDATING_FUNCTIONS = args.updating_functions
    elif len(args.updating_functions) == 1 and args.updating_functions[0] == -1:
        UV.UPDATING_FUNCTIONS = None
    try:
        UV.validateUpdatedVectors()
    except BaseException as e:
        log.error(f"Failed to validated the updated vectors, check the '--selected-inputs', '--selected-labels', and '--updating_functions' flags", 1, e)

    # Global model architecture flags
    if args.seq_len < 1:
        log.error(f"The model input sequence length must be at least 1, got: {args.seq_len}", 1)
    if not (0 <= args.left_offset < args.seq_len):
        log.error(f"The left offset must be between 0 (included) and the input sequence length (here set to {args.seq_len}, excluded), got: {args.left_offset}", 1)
    if not (0 < args.right_offset <= args.seq_len):
        log.error(f"The right offset must be between 0 (excluded) and the input sequence length (here set to {args.seq_len}, included), got: {args.left_offset}", 1)
    if args.left_offset >= args.right_offset:
        log.error(f"The left offset must be strictly inferior to the right offset, got respectively: {args.left_offset} and {args.right_offset}", 1)
    if not args.right_offset - args.left_offset >= args.seq_len - args.right_offset + args.left_offset:
        log.error(f"When using left and/or right offset, the number of predicted instruction in the output window must be equal or greater than the number of ignored instructions. In other words, the following condition must be met: `rightOffset - leftOffset >= sequenceLength - rightOffset + leftOffset`. Got the following values: left offset = {args.left_offset}, right offset = {args.right_offset}, and sequence length = {args.seq_len}", 1)
    if not (0 <= args.dropout < 1):
        log.error(f"The dropout rate must be within the range [0, 1), got: {args.dropout}", 1)

    # Architecture specific flags
    if args.nb_layers < 1:
        log.error(f"The number of layers for Transformers, bi-LSTM, Mamba, PatchTST, and iTransformer must be strictly positive, got: {args.nb_layers}", 1)
    if args.embed_dim < 1:
        log.error(f"The embedding dimension (or hidden size) for Transformers, bi-LSTM, Mamba, PatchTST, and iTransformer must be strictly positive, got: {args.embed_dim}", 1)
    if args.nb_attention_heads < 1:
        log.error(f"The number of attention heads for Transformers, PatchTST, and iTransformer must be strictly positive, got: {args.nb_layers}", 1)
    if args.embed_dim % args.nb_attention_heads != 0:
        log.error(f"The embedding dimension must be divisible by the number of attention heads, got respectively: {args.embed_dim} and {args.nb_attention_heads}", 1)
    if args.feed_forward_dim < 1:
        log.error(f"The feed-forward dimension must be strictly positive, got: {args.feed_forward_dim}", 1)
    if args.d_state < 1:
        log.error(f"The Mamba SSM state expansion factor must be strictly positive, got: {args.d_state}", 1)
    if args.d_conv < 1:
        log.error(f"The Mamba local convolution width must be strictly positive, got: {args.d_conv}", 1)
    if args.expand < 1:
        log.error(f"The Mamba block expansion factor must be strictly positive, got: {args.expand}", 1)
    if args.patch_length < 1:
        log.error(f"The patch length for PatchTST models must be strictly positive, got: {args.patch_length}", 1)
    if args.stride < 1:
        log.error(f"The stride for PatchTST models must be strictly positive, got: {args.stride}", 1)
    if args.model_type == "LinearRegression" and args.linear_hidden_sizes[-1] != UV.TRUE_LABEL_VECTOR_SIZE:
        log.error(f"The last layer of the linear regression model must have a size equal to the label vector size (which is {UV.TRUE_LABEL_VECTOR_SIZE} with the current vector updates), got: {args.linear_hidden_sizes[-1]}", 1)

    return args

@Utils.timeit
def trainModel(
        model: nn.Module,
        trainLoader: td.DataLoader,
        evalLoader: td.DataLoader,
        nb_epoch: int,
        stop_condition: int,
        modelfile: str,
        optimizer: torch.optim.Optimizer,
        lossFunction: Utils.LossFunction,
        lossfile: str,
        prev_epoch: int,
        is_special_startVel_loss: bool
    ) -> int:
    """
    Main training function.

    Parameters:
    - model:                the nn.Module model to train
    - trainLoader:          data loader for the training dataset
    - evalLoader:           data loader for the validation dataset
    - nb_epoch:             maximum number of training epoch
    - stop_condition:       number of epoch required to stop the training without improvement over the validation dataset
    - modelfile:            model save file name
    - optimizer:            a pytorch model training optimizer, like Adam or SGD
    - lossFunction          a pytorch module implementing the loss, must return a tuple of the total loss, and the individual losses of each tasks
    - lossfile:             file path to write the epoch loss
    - prev_epoch:           an int representing the number of epochs realised for the potential previous training

    Returns a tuple of two lists: mean mini-batch training losses (of each epoch), and mean mini-batch validation losses (of each epoch).
    """
    log.title("Start of training")
    log.notice(f"Optimizer used: {type(optimizer)}")
    
    # Training local variables initialization
    best_loss = float('inf')
    patience = stop_condition
    early_stopped = 0
    broke_out = False
    nb_batch_train = len(trainLoader)
    nb_batch_eval = len(evalLoader)
    process = psutil.Process()

    total_train_loss: torch.Tensor = torch.zeros((len(trainLoader), 1), device=model.device, dtype=model.floatType)
    total_val_loss: torch.Tensor = torch.zeros((len(evalLoader), 1), device=model.device, dtype=model.floatType)
    separate_train_loss: torch.Tensor = torch.zeros((len(trainLoader), lossFunction.num_tasks), device=model.device, dtype=model.floatType)
    separate_valid_loss: torch.Tensor = torch.zeros((len(evalLoader), lossFunction.num_tasks), device=model.device, dtype=model.floatType)

    # Temporary model save paths
    best_model_params_path = os.path.join("./tmp/", f"best_{modelfile}.pt")
    last_epoch_model_params_path = os.path.join("./tmp/last_epoch/", f"last_epoch_{modelfile}.pt")
    last_batch_model_params_path = os.path.join("./tmp/last_batch/", f"last_batch_{modelfile}.pt")

    # Epoch loop
    for epoch in range(nb_epoch):
        epoch += prev_epoch
        total_train_loss.zero_()
        total_val_loss.zero_()
        separate_train_loss.zero_()
        separate_valid_loss.zero_()
        
        # Train
        model.train()
        lossFunction.train()
        log.emptyLines(verbose_level=1)
        i = 0
        # Mini-batch loop
        for batch in trainLoader:
            data: torch.Tensor = batch[0]
            target: torch.Tensor = batch[1]
            optimizer.zero_grad()
            output = model(data)
            if not is_special_startVel_loss:
                loss: tuple[torch.Tensor, torch.Tensor] = lossFunction(output, target, epoch + 1)
            else:
                loss: tuple[torch.Tensor, torch.Tensor] = lossFunction(output, target, data)
            if isnan(loss[0].item()):
                log.eraseLine(1)
                log.warning(f"At epoch {epoch + 1}/{nb_epoch + prev_epoch}, batch {i}/{nb_batch_train}: reached NaN loss value.")
                log.warning(f"Separate loss values: {loss[1]}")
                log.warning(f"Do input or label contain NaN value: {'yes' if torch.any(data.isnan()).logical_or(torch.any(target.isnan())) else 'no'}")
                log.warning(f"Does prediction contain NaN value: {'yes' if torch.any(output.isnan()) else 'no'}")
                log.emptyLines(verbose_level=1)
                try:
                    checkpoint = torch.load(last_batch_model_params_path, weights_only=False)
                    model.load_state_dict(checkpoint["model_state"])
                    lossFunction.log_sigma.data.copy_(checkpoint["loss_state"])
                except BaseException as e:
                    log.eraseLine(1)
                    log.warning(f"Could not load last batch model's weights.", e)
                    log.emptyLines(verbose_level=1)
                broke_out = True
                break 
            loss[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            total_train_loss[i] = loss[0].detach()
            separate_train_loss[i, :] = loss[1].detach()
            i += 1
            if i % 100 == 0:
                cpu_mem_usage = process.memory_info().rss
                cpu_mem_max = psutil.virtual_memory().total
                if model.device.type == "cuda":
                    gpu_mem_usage = torch.cuda.memory_allocated()
                    gpu_mem_max = torch.cuda.memory_reserved()
                log.eraseLine(1)
                log.debug(f"Epoch {epoch + 1}, train batch [{i}/{nb_batch_train}]: train loss = {loss[0].item()}. CPU memory used: {Utils.format_memory_usage(cpu_mem_usage)}/{Utils.format_memory_usage(cpu_mem_max)} ({(cpu_mem_usage * 100 / cpu_mem_max):.2f} %){f', GPU memory used: {Utils.format_memory_usage(gpu_mem_usage)}/{Utils.format_memory_usage(gpu_mem_max)} ({(gpu_mem_usage * 100 / gpu_mem_max):.2f} %)' if model.device.type == 'cuda' else ''}.")
            if i % 50000 == 0:
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "loss_state": lossFunction.log_sigma.detach().cpu(),
                        "last_epoch": epoch + 1,
                        "loss_type": lossFunction.lossName,
                        "loss_log_norm": lossFunction.log_normalization,
                        "loss_kendall_mtask": lossFunction.multi_task,
                        "loss_epoch_alpha": lossFunction.alpha,
                        "loss_epoch_beta": lossFunction.beta,
                        "selected_inputs": UV.SELECTED_INPUTS,
                        "selected_labels": UV.SELECTED_LABELS,
                        "updating_functions": [f.__name__ for f in UV.UPDATING_FUNCTIONS],
                        "log_norm_epsilon": Constants.DEFAULT_LOG_NORM_EPSILON,
                        "optimizer": optimizer.state_dict()
                    },
                    last_batch_model_params_path
                    )
            del data, target, output, loss
        # Validation
        model.eval()
        lossFunction.eval()
        with torch.no_grad():
            i = 0
            # Mini-batch loop
            for batch in evalLoader:
                data: torch.Tensor = batch[0]
                target: torch.Tensor = batch[1]
                output: torch.Tensor = model(data)
                if not is_special_startVel_loss:
                    loss: tuple[torch.Tensor, torch.Tensor] = lossFunction(output, target, epoch + 1)
                else:
                    loss: tuple[torch.Tensor, torch.Tensor] = lossFunction(output, target, data)
                total_val_loss[i] = loss[0].detach()
                separate_valid_loss[i, :] = loss[1].detach()
                i += 1
                if i % 100 == 0:
                    cpu_mem_usage = process.memory_info().rss
                    cpu_mem_max = psutil.virtual_memory().total
                    if model.device.type == "cuda":
                        gpu_mem_usage = torch.cuda.memory_allocated()
                        gpu_mem_max = torch.cuda.memory_reserved()
                    log.eraseLine(1)
                    log.debug(f"Epoch {epoch + 1}, train batch [{i}/{nb_batch_train}]: train loss = {loss[0].item()}. CPU memory used: {Utils.format_memory_usage(cpu_mem_usage)}/{Utils.format_memory_usage(cpu_mem_max)} ({(cpu_mem_usage * 100 / cpu_mem_max):.2f} %){f', GPU memory used: {Utils.format_memory_usage(gpu_mem_usage)}/{Utils.format_memory_usage(gpu_mem_max)} ({(gpu_mem_usage * 100 / gpu_mem_max):.2f} %)' if model.device.type == 'cuda' else ''}.")
                del data, target, output, loss
        
        # Process the losses of this epoch
        train_loss = total_train_loss.mean().item()
        eval_loss = total_val_loss.mean().item()
        mean_train = separate_train_loss.mean(0)
        mean_valid = separate_valid_loss.mean(0)

        with open(lossfile, 'a') as f:
            line = f"{epoch + 1},{train_loss},{f','.join([f'{mean_train[j].item()}' for j in range(mean_train.shape[0])])}"
            line += f",{eval_loss},{f','.join([f'{mean_valid[j].item()}' for j in range(mean_valid.shape[0])])}\n"
            f.write(line)
        
        # Prints and model save if required
        cpu_mem_usage = process.memory_info().rss
        cpu_mem_max = psutil.virtual_memory().total
        if model.device.type == "cuda":
            gpu_mem_usage = torch.cuda.memory_allocated()
            gpu_mem_max = torch.cuda.memory_reserved()
        log.eraseLine(1)
        log.info(f"Epoch [{epoch+1}/{nb_epoch + prev_epoch}], Train loss: {train_loss}, Eval loss: {eval_loss}. CPU memory used: {Utils.format_memory_usage(cpu_mem_usage)}/{Utils.format_memory_usage(cpu_mem_max)} ({(cpu_mem_usage * 100 / cpu_mem_max):.2f} %){f', GPU memory used: {Utils.format_memory_usage(gpu_mem_usage)}/{Utils.format_memory_usage(gpu_mem_max)} ({(gpu_mem_usage * 100 / gpu_mem_max):.2f} %)' if model.device.type == 'cuda' else ''}.")
        torch.save(
            {
                "model_state": model.state_dict(),
                "loss_state": lossFunction.log_sigma.detach().cpu(),
                "last_epoch": epoch + 1,
                "loss_type": lossFunction.lossName,
                "loss_log_norm": lossFunction.log_normalization,
                "loss_kendall_mtask": lossFunction.multi_task,
                "loss_epoch_alpha": lossFunction.alpha,
                "loss_epoch_beta": lossFunction.beta,
                "selected_inputs": UV.SELECTED_INPUTS,
                "selected_labels": UV.SELECTED_LABELS,
                "updating_functions": [f.__name__ for f in UV.UPDATING_FUNCTIONS],
                "log_norm_epsilon": Constants.DEFAULT_LOG_NORM_EPSILON,
                "optimizer": optimizer.state_dict()
            },
            last_epoch_model_params_path
            )
        if (eval_loss < best_loss): # If this epoch has the best resulsts on the validation dataset, save the weights
            best_loss = eval_loss
            patience = stop_condition
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "loss_state": lossFunction.log_sigma.detach().cpu(),
                    "last_epoch": epoch + 1,
                    "loss_type": lossFunction.lossName,
                    "loss_log_norm": lossFunction.log_normalization,
                    "loss_kendall_mtask": lossFunction.multi_task,
                    "loss_epoch_alpha": lossFunction.alpha,
                    "loss_epoch_beta": lossFunction.beta,
                    "selected_inputs": UV.SELECTED_INPUTS,
                    "selected_labels": UV.SELECTED_LABELS,
                    "updating_functions": [f.__name__ for f in UV.UPDATING_FUNCTIONS],
                    "log_norm_epsilon": Constants.DEFAULT_LOG_NORM_EPSILON,
                    "optimizer": optimizer.state_dict()
                },
                best_model_params_path
                )
        else:
            patience -= 1
            if patience == 0: # If the stop condition is met
                log.info(f"Early stopping at epoch: [{epoch+1}/{nb_epoch}]")
                early_stopped = epoch + 1
                break
        if broke_out:
            try:
                log.notice(f"Reloading the model's state of epoch {epoch + 1} (best validation results).")
                checkpoint = torch.load(best_model_params_path, weights_only=False)
                model.load_state_dict(checkpoint["model_state"])
                lossFunction.log_sigma.data.copy_(checkpoint["loss_state"])
            except BaseException as e:
                if not os.path.isfile(best_model_params_path):
                    log.warning(f"Training seems to have failed because no best model was found.")
                else:
                    log.warning(f"Failed to load the best model.", e)
            break
    
    # Training complete
    # Reloads the best model's weights
    try:
        if early_stopped != 0:
            log.notice(f"Reloading the model's state of epoch {early_stopped} (best validation results).")
            checkpoint = torch.load(best_model_params_path, weights_only=False)
            model.load_state_dict(checkpoint["model_state"])
            lossFunction.log_sigma.data.copy_(checkpoint["loss_state"])
        log.notice(f"Model's weights backup saved at {best_model_params_path}")
    except BaseException as e:
        if not os.path.isfile(best_model_params_path):
            log.warning(f"Training seems to have failed because no best model was found.")
        else:
            log.warning(f"Failed to load the best model.", e)

    log.emptyLines(verbose_level=1)
    log.title("End of training\n")
    return epoch + 1

@Utils.timeit
def testModel(model: nn.Module, dataset: td.DataLoader, csv_file: str, lossFunction: Utils.LossFunction, is_special_startVel_loss: bool) -> tuple[Tensor, float, float]:
    """
    Test of the model on the test dataset.

    Parameters:
    - model:            the nn.Module variable of the model
    - dataset:          torch dataloader for the test dataset
    - csv_file:         path to the result CSV file
    - lossFunction:     a pytorch module implementing the loss, must return a tuple of the total loss and a tensor of each individual task loss

    Returns a tuple containing: mean test mini-batch loss, the predicted print time of the full test dataset, the real print time of the test dataset.
    """
    model.eval()
    lossFunction.eval()
    total_loss: torch.Tensor = torch.zeros(len(dataset), device=model.device, dtype=model.floatType)
    predict: torch.Tensor = torch.zeros(len(dataset), device=model.device, dtype=model.floatType)
    labels: torch.Tensor = torch.zeros(len(dataset), device=model.device, dtype=model.floatType)
    nb_batch = len(dataset)
    # No gradient processing, and opening the result file for writing
    with torch.no_grad(), open(csv_file, 'w+') as f:
        f.write(f"Batch prediction,Batch label,Batch loss,{','.join([f'Loss {i}' for i in range(1, model.label_vector_size + 1)])},Batch process time (s)\n")
        log.emptyLines(verbose_level=1)
        i = 0
        # Mini batch loop
        for i, batch in enumerate(dataset):
            data: torch.Tensor = batch[0]
            target: torch.Tensor = batch[1]
            tmp = time.time()
            output: torch.Tensor = model(data)
            process_time = time.time() - tmp
            if not is_special_startVel_loss:
                loss: tuple[torch.Tensor, torch.Tensor] = lossFunction(output, target, 1)
            else:
                loss: tuple[torch.Tensor, torch.Tensor] = lossFunction(output, target, data)
            if model.trained_on_log_target:
                output = torch.exp(output) - Constants.DEFAULT_LOG_NORM_EPSILON

            total_loss[i] = loss[0]
            predict[i] = output[..., 0].sum()
            labels[i] = target[..., 0].sum()

            f.write(
                f"{output[..., 0].sum().item():.6f},{target[..., 0].sum().item():.6f},{loss[0].item():.6f},{','.join([f'{l:.6f}' for l in loss[1]])},\
{process_time:.6f}\n"
                )
            i += 1
            if i % 100 == 0:
                log.eraseLine(1)
                log.debug(f"Model testing: batch [{i}/{nb_batch}]")
        log.eraseLine(1)
    return total_loss.mean().item(), predict.sum().item(), labels.sum().item()

def main() -> None:
    # Main variables initialization
    global log
    parser = argparse.ArgumentParser()
    arguments(parser)
    args = parse(parser)

    if args.verbose >= 0 and args.quiet == 0:
        verbose_level = args.verbose
    elif args.verbose == 0 and args.quiet > 0:
        verbose_level = - args.quiet
    else:
        log.error(f"Cannot execute the program in both quiet and verbose mode.", 1)

    if args.random_seed is not None:
        Constants.RANDOM_SEED = args.random_seed
        log.info(f"Random seed used: {Constants.RANDOM_SEED}")
    if args.log_epsilon is not None:
        Constants.DEFAULT_LOG_NORM_EPSILON = args.log_epsilon
        log.info(f"Log-normalization epsilon used: {Constants.DEFAULT_LOG_NORM_EPSILON}")

    writesLog = (args.model_folder != "None")

    log = Logger(verbose_level=verbose_level, writesLog=writesLog, prints_thread_id=False)

    os.makedirs("./tmp", exist_ok=True)
    
    log.emptyLines()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_printoptions(sci_mode=True)
    
    log.info(f"Device used: {device}")

    cpu_generator = torch.Generator(device='cpu')
    cpu_generator.manual_seed(Constants.RANDOM_SEED)
    gpu_generator = torch.Generator(device=device)
    gpu_generator.manual_seed(Constants.RANDOM_SEED)

    lossFunction = None
    prev_epoch = None

    # Model architecture parsing
    if args.pretrained_model_path == None:
        
        if args.model_type == "Transformer":
            model = TransformerModel(
                args.seq_len,
                UV.TRUE_INPUT_VECTOR_SIZE,
                UV.TRUE_LABEL_VECTOR_SIZE,
                args.left_offset,
                args.right_offset,
                device,
                embed_dim=args.embed_dim,
                nb_head=args.nb_attention_heads,
                feedforward_dim=args.feed_forward_dim,
                nlayers=args.nb_layers,
                dropout=args.dropout,
                log=log,
                generator=gpu_generator,
                trained_on_log_target=args.loss_log_norm
            )
        
        elif args.model_type == "BiLSTM":
            model = BiLSTMModel(
                args.seq_len,
                UV.TRUE_INPUT_VECTOR_SIZE,
                UV.TRUE_LABEL_VECTOR_SIZE,
                args.left_offset,
                args.right_offset,
                device,
                embed_dim=args.embed_dim,
                nlayers=args.nb_layers,
                dropout=args.dropout,
                log=log,
                generator=gpu_generator,
                trained_on_log_target=args.loss_log_norm
            )
        
        elif args.model_type == "Mamba":
            model = MambaModel(
                args.seq_len,
                UV.TRUE_INPUT_VECTOR_SIZE,
                UV.TRUE_LABEL_VECTOR_SIZE,
                args.left_offset,
                args.right_offset,
                device,
                embed_dim=args.embed_dim,
                nlayers=args.nb_layers,
                dState=args.d_state,
                dConv=args.d_conv,
                expand=args.expand,
                dropout=args.dropout,
                log=log,
                generator=gpu_generator,
                trained_on_log_target=args.loss_log_norm
            )

        elif args.model_type == "PatchTST":
            model = PatchTSTModel(
                args.seq_len,
                UV.TRUE_INPUT_VECTOR_SIZE,
                UV.TRUE_LABEL_VECTOR_SIZE,
                args.left_offset,
                args.right_offset,
                device,
                embed_dim=args.embed_dim,
                nlayers=args.nb_layers,
                patch_len=args.patch_length,
                stride=args.stride,
                n_heads=args.nb_attention_heads,
                d_ff=args.feed_forward_dim,
                dropout=args.dropout,
                floatType=torch.float32,
                log=log,
                generator=gpu_generator,
                trained_on_log_target=args.loss_log_norm
            )

        elif args.model_type == "iTransformer":
            model = iTransformerModel(
                args.seq_len,
                UV.TRUE_INPUT_VECTOR_SIZE,
                UV.TRUE_LABEL_VECTOR_SIZE,
                args.left_offset,
                args.right_offset,
                device,
                embed_dim=args.embed_dim,
                nb_head=args.nb_attention_heads,
                feedforward_dim=args.feed_forward_dim,
                nlayers=args.nb_layers,
                dropout=args.dropout,
                log=log,
                generator=gpu_generator,
                trained_on_log_target=args.loss_log_norm
            )
        
        elif args.model_type == "LinearRegression":
            hidden_sizes = args.linear_hidden_sizes if len(args.linear_hidden_sizes) > 0 else []
            model = LinearRegressionModel(
                UV.TRUE_INPUT_VECTOR_SIZE,
                UV.TRUE_LABEL_VECTOR_SIZE,
                hidden_sizes,
                device,
                dropout=args.dropout,
                log=log,
                generator=gpu_generator,
                trained_on_log_target=args.loss_log_norm
            )
        
        elif args.model_type == "ConstantMean":
            model = ConstantMeanModel(
                UV.TRUE_INPUT_VECTOR_SIZE,
                UV.TRUE_LABEL_VECTOR_SIZE,
                device,
                log=log
            )
        
        elif args.model_type == "FromTrapez":
            model = PredFromTrapez(
                UV.TRUE_INPUT_VECTOR_SIZE,
                UV.TRUE_LABEL_VECTOR_SIZE,
                args.seq_len - 1,
                device,
                log=log
            )
    
        optimizer = None
    
    else: # A model's weights were given as argument, parses the architecture based on the file name
        model, lossFunction, prev_epoch, optimizer = Utils.parseModelArchitecture(args.pretrained_model_path, device, torch.float32, args.dropout, args.nb_epoch, log)

    if args.forced_file_name is None:
        filename = f"{model.getFilename()}_seed-{Constants.RANDOM_SEED}"
    else:
        filename = args.forced_file_name

    needsSpecialLoss = all([v in UV.SELECTED_INPUTS for v in [6, 7]]) and UV.addDeltaCoordsAndAngle == UV.UPDATING_FUNCTIONS[-1] and UV.SELECTED_LABELS == [1]

    if needsSpecialLoss and not model.right_offset + 1 == model.nbInstrPerSample:
        log.warning(f"Detected the need for the special start velocity only MSE loss function, but the prediction model right offset is not {model.nbInstrPerSample - 1}!")

    if lossFunction is None:
        if needsSpecialLoss:
            lossFunction = Utils.StartVelOnlyLoss(
                device=device,
                dtype=model.floatType,
                lambda_1=args.lambda_1,
                lambda_2=args.lambda_2,
                lambda_3=args.lambda_3,
                lambda_4=args.lambda_4,
                left_offset=0,
                right_offset=model.right_offset
            )
            if lossFunction.log_normalization != model.trained_on_log_target:
                log.error(f"The loss function and the model have a different target for the log normalization!", 1)
        else:
            lossFunction = Utils.LossFunction(
                model.label_vector_size,
                model.device,
                model.floatType,
                loss_function=args.loss_type,
                log_normalization=args.loss_log_norm,
                kendall_multi_task=args.loss_kendall,
                alpha=args.task_alpha,
                beta=args.task_beta
                )
    if prev_epoch is None:
        prev_epoch = 0
    if optimizer is None and not (args.model_type =="ConstantMean" or args.model_type == "FromTrapez"):
        optimizer = torch.optim.Adam(list(model.parameters()) + list(lossFunction.parameters()), lr=args.learning_rate)
    model.summary()
    log.info(f"Loss setup: function used = {lossFunction.lossName} ; does log normalization = {lossFunction.log_normalization} (with log norm epsilon = {Constants.DEFAULT_LOG_NORM_EPSILON}); uses Kendall's multi task weighting = {lossFunction.multi_task} ; epoch task weighting alpha = {lossFunction.alpha} ; epoch task weighting beta = {lossFunction.beta}")
    log.info(f"Selected input vector indexes: {UV.SELECTED_INPUTS} (if None, all are retained)")
    log.info(f"Selected label vector indexes: {UV.SELECTED_LABELS} (if None, all are retained)")
    funcs = ", ".join([f.__name__ for f in UV.UPDATING_FUNCTIONS])
    log.info(f"Used input vector updating functions: {funcs}")
    log.emptyLines()

    # Datasets loading
    log.info("Started building the dataset(s).")
    start_time = time.time()
    train_dataset_full = vd.VectorDataset(
        args.train_dataset,
        model.nbInstrPerSample,
        Constants.DEFAULT_INPUT_SIZE,
        Constants.DEFAULT_LABEL_SIZE,
        model.left_offset,
        model.right_offset,
        device,
        log=log,
        random_seed=Constants.RANDOM_SEED,
        masked_inputs=UV.SELECTED_INPUTS,
        masked_labels=UV.SELECTED_LABELS,
        append_input_vectors=UV.UPDATING_FUNCTIONS
    )
    train_dl_time = time.time() - start_time

    if args.test_dataset == "FromTrain":
        train_dataset_full, test_dataset = train_dataset_full.splitDataset(0.8)
    elif args.test_dataset is not None:
        start_time = time.time()
        test_dataset = vd.VectorDataset(
            args.test_dataset,
            model.nbInstrPerSample,
            Constants.DEFAULT_INPUT_SIZE,
            Constants.DEFAULT_LABEL_SIZE,
            model.left_offset,
            model.right_offset,
            device,
            log=log,
            masked_inputs=UV.SELECTED_INPUTS,
            masked_labels=UV.SELECTED_LABELS,
            append_input_vectors=UV.UPDATING_FUNCTIONS
        )
        test_dl_time = time.time() - start_time

    if args.valid_dataset is not None:
        start_time = time.time()
        evalDataset = vd.VectorDataset(
            args.valid_dataset,
            model.nbInstrPerSample,
            Constants.DEFAULT_INPUT_SIZE,
            Constants.DEFAULT_LABEL_SIZE,
            model.left_offset,
            model.right_offset,
            device,
            log=log,
            random_seed=Constants.RANDOM_SEED,
            masked_inputs=UV.SELECTED_INPUTS,
            masked_labels=UV.SELECTED_LABELS,
            append_input_vectors=UV.UPDATING_FUNCTIONS
        )
        valid_dl_time = time.time() - start_time
    else:
        trainDataset, evalDataset = train_dataset_full.splitDataset(0.8)
    
    log.info(f"Done.")
    log.info(f"Took {Utils.format_time(train_dl_time)} for the training dataset.")
    if args.valid_dataset is not None:
        log.info(f"Took {Utils.format_time(valid_dl_time)} for the validation dataset.")
    if args.test_dataset is not None and args.test_dataset != "FromTrain":
        log.info(f"Took {Utils.format_time(test_dl_time)} for the testing dataset.")
    log.emptyLines()

    log.info(f"Training dataset summary.")
    trainDataset.summary()
    log.info(f"Validation dataset summary.")
    evalDataset.summary()
    if args.test_dataset is not None:
        log.info(f"Test dataset summary.")
        test_dataset.summary()

    # PyTorch dataloaders
    train_dl = td.DataLoader(
        trainDataset,
        batch_sampler=Utils.BatchSampler(
            len(trainDataset),
            args.batch_size,
            Constants.RANDOM_SEED
        )
    )
    eval_dl = td.DataLoader(
        evalDataset,
        batch_size=args.batch_size,
        shuffle=False,
        generator=cpu_generator
    )
    if args.test_dataset is not None:
        test_dl = td.DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            generator=cpu_generator
        )
    log.notice(f"Train dataset length: {len(trainDataset)} ; eval dataset length: {len(evalDataset)}{f' ; test dataset length: {len(test_dataset)}' if args.test_dataset is not None else ''}")
    log.emptyLines()

    loss_folder = args.loss_folder
    try:
        os.makedirs(loss_folder)
    except FileExistsError:
        pass
    except (OSError, PermissionError):
        log.warning("Failed to create the folder for the loss.csv file, it will be saved in the current directory.")
        loss_folder = "."
    loss_name = Utils.get_next_versioned_filename(f"{loss_folder}/loss_{filename}.csv")

    os.makedirs("./tmp/last_epoch/", exist_ok=True)
    os.makedirs("./tmp/last_batch/", exist_ok=True)
    
    # Training
    if not (args.model_type =="ConstantMean" or args.model_type == "FromTrapez"):
        with open(loss_name, 'w+') as f:
            if not needsSpecialLoss:
                f.write(f"Epoch,Train loss,{','.join([f'Train value {i + 1} loss' for i in range(model.label_vector_size)])}")
                f.write(f",Eval loss,{','.join([f'Eval value {i + 1} loss' for i in range(model.label_vector_size)])}\n")
            else:
                f.write(f"Epoch,Train loss,{','.join([f'Train loss penalty {i + 1}' for i in range(4)])}")
                f.write(f",Eval loss,{','.join([f'Eval loss penalty {i + 1}' for i in range(4)])}\n")
        last_epoch, train_time = trainModel(
            model=model,
            trainLoader=train_dl,
            evalLoader=eval_dl,
            nb_epoch=args.nb_epoch,
            stop_condition=args.stop_condition,
            modelfile=filename,
            optimizer=optimizer,
            lossFunction=lossFunction,
            lossfile=loss_name,
            prev_epoch=prev_epoch,
            is_special_startVel_loss=needsSpecialLoss
        )
        log.info(f"Training completed, took {Utils.format_time(train_time)}.")
    else:
        last_epoch = 1

    # Testing
    if args.test_dataset is not None:
        log.info(f"Started predicting on the test dataset with the trained model ...")
        result_csv_file = f"./tmp/test_results_{filename}.csv"

        (test_loss, predicted, actual), test_time = testModel(
            model,
            test_dl,
            result_csv_file,
            lossFunction,
            needsSpecialLoss
        )

        log.info(f"Done, testing took {Utils.format_time(test_time)}, test loss : {test_loss}.\n\tPredicted a print time of {Utils.format_time(predicted)} on the full test dataset, while the actual print time is {Utils.format_time(actual)} (on {len(test_dataset) * (test_dataset.right_offset - test_dataset.left_offset)} G-code instructions).")
    else:
        log.info(f"No test dataset folder was provided, skipped model testing.")
    
    # Train and test done, save results if asked (loss per epoch, test results, model weights)
    if args.model_folder != "None":
        test_name = Utils.get_next_versioned_filename(f"./results/batch_tests/test_results_{filename}.csv")
        try:
            os.makedirs("./results/batch_tests", exist_ok=True)
        except FileExistsError:
            pass # Should never happen
        except (OSError, PermissionError) as e:
            log.warning("Failed to create the test results folder, CSV file will be saved in the current directory.", e)
            test_name = Utils.get_next_versioned_filename(f"./test_results_{filename}.csv")
        if args.test_dataset is not None:
            os.replace(result_csv_file, test_name)

        try:
            model_path = args.model_folder
            os.makedirs(args.model_folder)
        except FileExistsError:
            pass
        except (OSError, PermissionError) as e:
            log.warning("Failed to created the save folder, model will be saved in the current directory.", e)
            model_path = "./"
        finally:
            model_path = Utils.get_next_versioned_filename(os.path.join(model_path, filename + ".pt"))
        try:
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "loss_state": lossFunction.log_sigma.detach().cpu(),
                    "last_epoch": last_epoch,
                    "loss_type": lossFunction.lossName,
                    "loss_log_norm": lossFunction.log_normalization,
                    "loss_kendall_mtask": lossFunction.multi_task,
                    "loss_epoch_alpha": lossFunction.alpha,
                    "loss_epoch_beta": lossFunction.beta,
                    "selected_inputs": UV.SELECTED_INPUTS,
                    "selected_labels": UV.SELECTED_LABELS,
                    "updating_functions": [f.__name__ for f in UV.UPDATING_FUNCTIONS],
                    "log_norm_epsilon": Constants.DEFAULT_LOG_NORM_EPSILON,
                    "optimizer": optimizer.state_dict() if optimizer is not None else None
                },
                model_path
                )
            log.info(f"Model was successfully saved as {model_path}")
        except BaseException as e:
            log.warning("Failed to save the model.", e)
    else:
        try:
            os.remove(result_csv_file)
        except:
            pass
        try:
            os.remove(loss_name)
        except:
            pass

    log.emptyLines()
    # End of train, test, and save.

if __name__ == "__main__":
    main()
    
"""
End of file.
"""