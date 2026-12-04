import sys
import os
import argparse
import textwrap
import time
import datetime

import matplotlib.colors as colors
import numpy as np
import torch
import torch.utils.data as td
import operator
from typing import Callable
sys.path.insert(0,"..")
import Logger
import Utils
import Constants
from REPET.VectorDataset import VectorDataset
import REPET.UpdateVectors as UV
import matplotlib.pyplot as plt
log = Logger.Logger()

COLORMAPS = [
    "coolwarm", "coolwarm_r",
    "viridis", "viridis_r",
    "plasma", "plasma_r",
    "inferno", "inferno_r",
    "magma", "magma_r",
    "cividis", "cividis_r",
    "turbo", "turbo_r",
    "RdYlGn", "RdYlGn_r",
    "RdYlBu", "RdYlBu_r",
    "Spectral", "Spectral_r",
    "gray", "gray_r",
]

def arguments(parser: argparse.ArgumentParser) -> None:
    """
    Argument definition.
    """
    # Dataset path
    dataset_path = parser.add_argument_group(title="Dataset path")
    dataset_path.add_argument('-d', required=True, metavar="PATH", type=str, help=f"path of the dataset to explore, either a single DAT file or a folder")

    # Axis values selection
    axis_values = parser.add_argument_group(title="Displayed axis value flags")
    axis_values.add_argument('--input_x', required=False, default=None, type=int, metavar="INT", help=f"input vector index to use for the X axis, if not provided, '--label_x' must be")
    axis_values.add_argument('--label_x', required=False, default=None, type=int, metavar="INT", help=f"label vector index to use for the X axis, if not provided, '--input_x' must be")
    axis_values.add_argument('--input_y', required=False, default=None, type=int, metavar="INT", help=f"input vector index to use for the Y axis, if not provided, '--label_y' must be")
    axis_values.add_argument('--label_y', required=False, default=None, type=int, metavar="INT", help=f"label vector index to use for the Y axis, if not provided, '--input_y' must be")
    
    # Heatmap shape flags
    heatmap_shape = parser.add_argument_group(title="Heatmap shape controling flags")
    heatmap_shape.add_argument('-r', '--nb_range', dest='r', required=False, default=100, type=int, metavar="INT", help=f"number of pixels for each graph axis, default is 100")
    heatmap_shape.add_argument('--x_spacing', required=True, type=float, metavar="FLOAT", help=f"spacing value between the X axis ranges. For example, with value 0.1, the ranges will be [0.0, 0.1, 0.2, 0.3, ..., 10.0] with the default value of 100 for '-r'")
    heatmap_shape.add_argument('--y_spacing', required=True, type=float, metavar="FLOAT", help=f"spacing value between the Y axis ranges. For example, with value 0.1, the ranges will be [0.0, 0.1, 0.2, 0.3, ..., 10.0] with the default value of 100 for '-r'")
    
    # Figure names
    heatmap_style = parser.add_argument_group(title="Heatmap style controling flags")
    heatmap_style.add_argument('-x', required=True, type=str, metavar="STR", help=f"x axis legend")
    heatmap_style.add_argument('-y', required=True, type=str, metavar="STR", help=f"y axis legend")
    heatmap_style.add_argument('-c', required=False, type=str, default=None, metavar="STR", help=f"color grading legend, optional")
    heatmap_style.add_argument('-t', required=False, default="", type=str, metavar="STR", help=f"graphic title, optional, default is none")

    # Global flags
    globals = parser.add_argument_group(title="Optional global flags")
    globals.add_argument('--save_fig', default=None, type=str, required=False, metavar="PATH", help=f"add this flag to save the figure as PDF, flag value indicates the (potential relative folder path and) name for the figure file")
    globals.add_argument('-v', '--verbose', required=False, action='count', default=0, help=f"verbose level argument, if none specified, verbose level is 0, adds one to the latter for each time this argument is specified")
    globals.add_argument('-q', '--quiet', required=False, action='count', default=0, help=f"quiet level argument, if none specified, verbose level is 0, subtracts one to the latter for each time this argument is specified")
    globals.add_argument('-b', '--batch', dest='b', required=False, default=Constants.DEFAULT_BATCH_SIZE, type=int, metavar="INT", help=f"dataloader batch size, default is {Constants.DEFAULT_BATCH_SIZE}")

    # Axis operation controls
    operands = parser.add_argument_group(title="Optional operand controls for X and Y axes")
    operands.add_argument('-o', required=False, choices=["+", "-", "*", "/"], default=None, metavar="OP", help=f"operation transformation that will be applied to one of the axis")
    operands.add_argument('--xi_operand', required=False, default=None, type=int, metavar="INT", help=f"X operand input vector index to use for the X axis operation")
    operands.add_argument('--xl_operand', required=False, default=None, type=int, metavar="INT", help=f"X operand label vector index to use for the X axis operation")
    operands.add_argument('--yi_operand', required=False, default=None, type=int, metavar="INT", help=f"Y operand input vector index to use for the Y axis operation")
    operands.add_argument('--yl_operand', required=False, default=None, type=int, metavar="INT", help=f"Y operand label vector index to use for the Y axis operation")

    # Color grading parameters
    color_value = parser.add_argument_group(title="Optional color grading value control")
    color_value.add_argument('--color_i', required=False, default=None, type=int, metavar="INT", help=f"input vector index to use for the color grading, if neither this nor the 'color_l' flag is provided, the color grading will be the default behavior of instruction count")
    color_value.add_argument('--color_l', required=False, default=None, type=int, metavar="INT", help=f"label vector index to use for the color grading, if neither this nor the 'color_i' flag is provided, the color grading will be the default behavior of instruction count")
    color_value.add_argument('--log_color', required=False, default=False, action="store_true", help=f"add this flag to make the color gradient scale logarithmicaly")
    color_value.add_argument('--cmap', required=False, default=None, type=str, choices=COLORMAPS, metavar="NAME", help=f"colormap used for the color gradient, must be one of: {', '.join(COLORMAPS)}. A '_r' suffix reverses the colormap. If not provided, the default is 'coolwarm' (or 'RdYlGn' for the target speed reachability mode)")

    # Prediction model controls
    pred_models = parser.add_argument_group(title="Optional prediction model addon flags")
    pred_models.add_argument('-m', required=False, default=None, type=str, metavar="PATH", help=f"path to the trained prediction model")
    pred_models.add_argument('--pred_x', required=False, default=None, type=int, metavar="INT", help=f"prediction vector index to use for the X axis")
    pred_models.add_argument('--pred_y', required=False, default=None, type=int, metavar="INT", help=f"prediction vector index to use for the Y axis")
    pred_models.add_argument('--pred_c', required=False, default=None, type=int, metavar="INT", help=f"prediction vector index to use for the color grading")

    # G-code level metadata filtering of the dataset
    metadata = parser.add_argument_group(title="Optional G-code level metadata filtering flags")
    metadata.add_argument('--metadata', required=False, default=None, type=str, metavar="PATH", help=f"path to the metadata file corresponding to the given dataset, used only together with the '--column' and '--values' flags. When used together, this script will only consider files that match the given value in the given column from the given metadata file")
    metadata.add_argument('--column', required=False, default=None, type=str, metavar="STR", help=f"used only with the '--metadata' and the 'values' flags, see the help message of '--metadata'")
    metadata.add_argument('--values', required=False, default=None, nargs='+', type=str, metavar="ANY", help=f"used only with the '--metadata' and the 'column' flags, see the help message of '--metadata'. You can add several values after the flag (e.g. \"--values grid line star honeycomb\")")

    # Instruction level move type filtering of the dataset
    instr_filter = parser.add_argument_group(title="Optional instruction level metadata filtering flags")
    instr_filter.add_argument('--justsegtypes', required=False, default=None, nargs='+', type=str, metavar="STR", help=f"add this flag to limit this script to instructions of a certain move type, must be one of {', '.join([f'{v}' for v in Constants.MOVE_TYPES])}")
    instr_filter.add_argument('--applyandtomovetype', required=False, default=False, action='store_true', help=f"add this flag to apply the limitation to move types as an 'AND' instead of an 'OR'. For examle, if the '--justsegtypes' flag is set to 'infill travel', the default behavior will display the heatmap for instructions that are either infill or travel. If you add this flag, the heatmap will instead be displayed for instructions that are both infill and travel")

    # Special flags, for more specific behaviors
    specials = parser.add_argument_group(title="Special flags for more specific behaviors")
    specials.add_argument('--color_as_smape', required=False, default=False, action='store_true', help=f"add this flag to make the color gradient the prediction sMAPE, requires the '-m' and '--pred_c' flags to be provided as well. The sMAPE is computed between the model prediction and the label at the vector index given by '--pred_c'")
    specials.add_argument('--color_as_speed_reachability', required=False, default=False, action='store_true', help=f"add this flag to make the color gradient the percentage of instruction that reach their target speed, for each square of the heatmap")
def parse(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """
    Parses the given arguments and check their integrity
    """
    args = parser.parse_args()
    if not os.path.isdir(args.d):
        log.error("The given path does not exist.", 1)
    if args.b < 0:
        log.error(f"Invalid batch size: {args.b}", 1)
    if args.r < 0:
        log.error("Number of ranges must be positive.", 1)

    if args.x_spacing < 0:
        log.error(f"The ranges spacing along the X axis cannot be negative.", 1)
    if args.y_spacing < 0:
        log.error(f"The ranges spacing along the Y axis cannot be negative.", 1)

    for ax in ("x", "y"):
        n = sum(getattr(args, f"{p}_{ax}") is not None for p in ("input", "label", "pred"))
        if n != 1:
            log.error(f"Exactly one of '--input_{ax}', '--label_{ax}' or '--pred_{ax}' must be given for the {ax.upper()} axis.", 1)

    if sum(v is not None for v in (args.color_i, args.color_l, args.pred_c)) > 1:
        log.error("Only one of '--color_i', '--color_l' or '--pred_c' can be given.", 1)
    if args.color_i is not None and not (0 <= args.color_i < UV.TRUE_INPUT_VECTOR_SIZE):
        log.error(f"The input vector value for the color grading must be included in (0, {UV.TRUE_INPUT_VECTOR_SIZE}(, but got {args.color_i}.", 1)
    if args.color_l is not None and not (0 <= args.color_l < UV.TRUE_LABEL_VECTOR_SIZE):
        log.error(f"The label vector value for the color grading must be included in (0, {UV.TRUE_LABEL_VECTOR_SIZE}(, but got {args.color_l}.", 1)

    if args.m is not None:
        if not os.path.isfile(args.m) or not args.m.endswith(".pt"):
            log.error(f"The given trained model path does not exist, or is not a PT file, got: {args.m}", 1)

    if args.m is None and any(v is not None for v in (args.pred_x, args.pred_y, args.pred_c)):
        log.error("'--pred_x/--pred_y/--pred_c' require a model ('-m').", 1)

    if args.color_as_smape and args.pred_c is None:
        log.error("'--color_as_smape' requires '--pred_c' to indicate which output value to compute the sMAPE on.", 1)

    if args.input_x is not None and not (0 <= args.input_x < UV.TRUE_INPUT_VECTOR_SIZE):
        log.error(f"The given X axis input vector index is out of range.", 1)
    if args.label_x is not None and not (0 <= args.label_x < UV.TRUE_LABEL_VECTOR_SIZE):
        log.error(f"The given X axis label vector index is out of range.", 1)
    if args.input_y is not None and not (0 <= args.input_y < UV.TRUE_INPUT_VECTOR_SIZE):
        log.error(f"The given Y axis input vector index is out of range.", 1)
    if args.label_y is not None and not (0 <= args.label_y < UV.TRUE_LABEL_VECTOR_SIZE):
        log.error(f"The given Y axis input vector index is out of range.", 1)

    if args.xi_operand is not None and args.xl_operand is not None:
        log.error(f"Both input and label X operand vector index cannot be set, only one.", 1)
    if args.yi_operand is not None and args.yl_operand is not None:
        log.error(f"Both input and label Y operand vector index cannot be set, only one.", 1)
    if args.o is None and any([x is not None for x in [args.xi_operand, args.xl_operand, args.yi_operand, args.yl_operand]]):
        log.error(f"An axis operand index was provided, but no operation to apply was given (with the '-o' flag).", 1)
    if args.xi_operand is not None and not (0 <= args.xi_operand < UV.TRUE_INPUT_VECTOR_SIZE):
        log.error(f"The given X axis operand input vector index is out of range.", 1)
    if args.xl_operand is not None and not (0 <= args.xl_operand < UV.TRUE_LABEL_VECTOR_SIZE):
        log.error(f"The given X axis operand label vector index is out of range.", 1)
    if args.yi_operand is not None and not (0 <= args.yi_operand < UV.TRUE_INPUT_VECTOR_SIZE):
        log.error(f"The given Y axis operand input vector index is out of range.", 1)
    if args.yl_operand is not None and not (0 <= args.yl_operand < UV.TRUE_LABEL_VECTOR_SIZE):
        log.error(f"The given Y axis operand label vector index is out of range.", 1)

    if args.metadata is not None and (not os.path.isfile(args.metadata) or not args.metadata.endswith(".csv")):
        log.error(f"The given metadata file does not exist or is not a CSV file: {args.metadata}.", 1)
    if (args.metadata is None or args.column is None or args.values is None) and not (args.metadata is None and args.column is None and args.values is None):
        log.error(f"If one of the 3 following flags is provided, the other two must also be: '--metadata', '--column', and '--values'.", 1)
    if args.justsegtypes is not None:
        if any([st not in Constants.MOVE_TYPES for st in args.justsegtypes]):
            log.error(f"One of the given segment move type {args.justsegtypes} is not part of the accepted values. Must be one of: {', '.join([f'{v}' for v in Constants.MOVE_TYPES])}", 1)
    return args

def main() -> None:

    parser = argparse.ArgumentParser(usage='%(prog)s [flags]', formatter_class=argparse.RawDescriptionHelpFormatter, description=textwrap.dedent('''\
            Script used to plot complex heatmap data from the 3DTime dataset vectorized G-code file format.

            The mandatory flags are:
                - "-d PATH": path to the dataset to draw the heatmap from
                - Either "--input_x INT" or "--label_x INT": indicate what vector index value to plot on the X axis (either from the input or label vector)
                - Either "--input_y INT" or "--label_y INT": indicate what vector index value to plot on the Y axis (either from the input or label vector)
                - "--x_spacing FLOAT": space between each pixel on the X axis. Not image wise, but vector value wise, e.g. with 100 ranges, a reasonable
                                       X space for target speed is 3 (since 3 times 100 is 300, the maximum target speed of the 3DTime dataset)
                - "--y_spacing FLOAT": space between each pixel on the Y axis. Same logic as for the X spacing
                - "-x STR": name of the X axis
                - "-y STR": name of the Y axis

            Note: vector index values are dependent on how the vectors are described in `REPET.UpdateVectors.py`. For example, if the variable
            `SELECTED_INPUTS` is None (aka default input vectors), plotting the target speed on the X axis requires: `--input_x 6`. If this same variable
            is set to for example `[6, 7, 8]`, plotting the target speed on the X axis then requires: `--input_x 0`.
            
            All other flags are optional, see below for details.
    '''))
    arguments(parser)
    args = parse(parser)

    if args.verbose >= 0 and args.quiet == 0:
        verbose_level = args.verbose
    elif args.verbose == 0 and args.quiet > 0:
        verbose_level = - args.quiet
    else:
        log.error(f"Cannot execute the program in both quiet and verbose mode.", 1)
    log = Logger.Logger(verbose_level=verbose_level)

    if args.metadata is not None:
        import pandas as pd
        metadata = pd.read_csv(args.metadata)
        if args.column not in metadata.columns:
            log.error(f"Could not find a column with name '{args.column}' in CSV file {args.metadata}", 1)
    else:
        metadata = None

    ops: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": operator.truediv,
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.m is not None:
        model, _, _, _ = Utils.parseModelArchitecture(args.m, device=device, floatType=torch.float32, dropout=0.0, nb_epoch=0, log=log, is_for_test=True)
        if args.pred_x is not None and not (0 <= args.pred_x < model.output_size[1]):
            log.error(f"The given X axis prediction vector value to display is not within the range (0, {model.output_size[1]}(, got: {args.pred_x}", 1)
        if args.pred_y is not None and not (0 <= args.pred_y < model.output_size[1]):
            log.error(f"The given Y axis prediction vector value to display is not within the range (0, {model.output_size[1]}(, got: {args.pred_y}", 1)
        if args.pred_c is not None and not (0 <= args.pred_c < model.output_size[1]):
            log.error(f"The given color grading value from the prediction vector is not within the range (0, {model.output_size[1]}(, got: {args.pred_c}", 1)
        model.summary()
        model.eval()
    else:
        model = None

    if args.color_as_smape and model is None:
        log.error(f"A trained model must be provided when using the '--color_as_smape' flag", 1)
    
    try:
        __TARGET_SPEED_INDEX = 6 if UV.SELECTED_INPUTS is None else UV.SELECTED_INPUTS.index(6)
    except:
        __TARGET_SPEED_INDEX = None
    try:
        __CRUISE_SPEED_INDEX = 2 if UV.SELECTED_LABELS is None else UV.SELECTED_LABELS.index(2)
    except:
        __CRUISE_SPEED_INDEX = None
    __START_ANGLE_INDEX = UV.TRUE_INPUT_VECTOR_SIZE - 1 if len(UV.UPDATING_FUNCTIONS) > 0 and UV.UPDATING_FUNCTIONS[-1] == UV.addDeltaCoordsAndAngle else None

    axes_sources: dict[str, dict[str, int | bool | str]] = {}

    axes_sources["x"] = {}
    axes_sources["x"]["source"] = "pred" if args.pred_x is not None else ("inputs" if args.input_x is not None else "labels")
    axes_sources["x"]["index"] = args.pred_x if args.pred_x is not None else (args.input_x if args.input_x is not None else args.label_x)
    axes_sources["x"]["isTargetSpeed"] = axes_sources["x"]["source"] == "inputs" and (axes_sources["x"]["index"] == __TARGET_SPEED_INDEX)
    axes_sources["x"]["isStartAngle"] = axes_sources["x"]["source"] == "inputs" and (axes_sources["x"]["index"] == __START_ANGLE_INDEX)

    axes_sources["y"] = {}
    axes_sources["y"]["source"] = "pred" if args.pred_y is not None else ("inputs" if args.input_y is not None else "labels")
    axes_sources["y"]["index"] = args.pred_y if args.pred_y is not None else (args.input_y if args.input_y is not None else args.label_y)
    axes_sources["y"]["isTargetSpeed"] = axes_sources["y"]["source"] == "inputs" and (axes_sources["y"]["index"] == __TARGET_SPEED_INDEX)
    axes_sources["y"]["isCruiseSpeed"] = axes_sources["y"]["source"] == "labels" and (axes_sources["y"]["index"] == __CRUISE_SPEED_INDEX)
    axes_sources["y"]["isStartAngle"] = axes_sources["y"]["source"] == "inputs" and (axes_sources["y"]["index"] == __START_ANGLE_INDEX)

    axes_sources["c"] = {}
    axes_sources["c"]["source"] = "pred" if args.pred_c is not None else ("inputs" if args.color_i is not None else ("labels" if args.color_l is not None else None))
    axes_sources["c"]["index"] = args.pred_c if args.pred_c is not None else (args.color_i if args.color_i is not None else args.color_l)
    axes_sources["c"]["isTargetSpeed"] = axes_sources["c"]["source"] == "inputs" and (axes_sources["c"]["index"] == __TARGET_SPEED_INDEX)
    axes_sources["c"]["isStartAngle"] = axes_sources["c"]["source"] == "inputs" and (axes_sources["c"]["index"] == __START_ANGLE_INDEX)

    axes_sources["xo"] = {}
    axes_sources["xo"]["source"] = "inputs" if args.xi_operand is not None else ("labels" if args.xl_operand is not None else None)
    axes_sources["xo"]["index"] = args.xi_operand if args.xi_operand is not None else (args.xl_operand if args.xl_operand is not None else None)
    axes_sources["xo"]["isTargetSpeed"] = axes_sources["xo"]["source"] == "inputs" and (axes_sources["xo"]["index"] == __TARGET_SPEED_INDEX)
    axes_sources["xo"]["isStartAngle"] = axes_sources["xo"]["source"] == "inputs" and (axes_sources["xo"]["index"] == __START_ANGLE_INDEX)

    axes_sources["yo"] = {}
    axes_sources["yo"]["source"] = "inputs" if args.yi_operand is not None else ("labels" if args.yl_operand is not None else None)
    axes_sources["yo"]["index"] = args.yi_operand if args.yi_operand is not None else (args.yl_operand if args.yl_operand is not None else None)
    axes_sources["yo"]["isTargetSpeed"] = axes_sources["yo"]["source"] == "inputs" and (axes_sources["yo"]["index"] == __TARGET_SPEED_INDEX)
    axes_sources["yo"]["isStartAngle"] = axes_sources["yo"]["source"] == "inputs" and (axes_sources["yo"]["index"] == __START_ANGLE_INDEX)

    __process_cruise_speed_reached: bool = axes_sources["x"]["isTargetSpeed"] and axes_sources["y"]["isCruiseSpeed"] and args.o is None

    if args.justsegtypes is not None and (UV.SELECTED_INPUTS is not None) and (8 not in UV.SELECTED_INPUTS):
        log.error(f"This script requires the input vectors to contain the information of the segment type for each instruction. Aka either `UV.SELECTED_INPUTS` in `UpdateVectors.py` is set to `None`, or it must contain the value `8`. Currently it is set to {UV.SELECTED_INPUTS}.", 1)

    total_isntrs = 0
    total_instrs_reaches_target_speed = 0

    x_ranges = [float(i * args.x_spacing) for i in range(args.r + 1)]
    y_ranges = [float(i * args.y_spacing) for i in range(args.r + 1)]
    instr_count = torch.zeros(
        (len(y_ranges), len(x_ranges)),
        dtype=torch.int64,
        device=device
    )

    log.info(f"Device used: {device}")

    start_time = time.time()
    if args.m is None:
        dataset = VectorDataset(args.d, 500, Constants.DEFAULT_INPUT_SIZE, Constants.DEFAULT_LABEL_SIZE, 0, 500, device, log=log,
                            masked_inputs=UV.SELECTED_INPUTS, masked_labels=UV.SELECTED_LABELS, append_input_vectors=UV.UPDATING_FUNCTIONS,
                            metadata=args.metadata, column=args.column, values=args.values)
        left_offset = 0
        right_offset = 500
    else:
        dataset = VectorDataset(args.d, model.nbInstrPerSample, Constants.DEFAULT_INPUT_SIZE, Constants.DEFAULT_LABEL_SIZE, model.left_offset, model.right_offset, device, log=log, masked_inputs=UV.SELECTED_INPUTS, masked_labels=UV.SELECTED_LABELS, append_input_vectors=UV.UPDATING_FUNCTIONS, metadata=args.metadata, column=args.column, values=args.values)
        left_offset = model.left_offset
        right_offset = model.right_offset
    dt_time = time.time() - start_time

    dataset.summary()

    dl = td.DataLoader(dataset, batch_size=args.b, shuffle=False, num_workers=0)
    nb_batch = len(dl)

    if args.color_as_speed_reachability:
        second_sum: torch.Tensor = torch.zeros(
            (len(y_ranges), len(x_ranges)),
            dtype=torch.int64,
            device=device
        )
        chunk_sum  = torch.zeros_like(second_sum)
    elif axes_sources["c"]["source"] is not None or args.color_as_smape:
        second_sum: torch.Tensor = torch.zeros(
            (len(y_ranges), len(x_ranges)),
            dtype=torch.float64,
            device=device
        )
        chunk_sum  = torch.zeros_like(second_sum)
    else:
        second_sum: torch.Tensor = None
    FLUSH_EVERY = 1000

    log.info(f"Dataset built, took {Utils.format_time(dt_time)}, started iterating ...")

    start_time = time.time()
    log.emptyLines(verbose_level=1)
    with torch.no_grad():
        for i, batch in enumerate(dl):

            # Base batch handling: filtering, naming, etc
            inputs, labels = batch

            if args.m is not None:
                pred: torch.Tensor = model(inputs)
                if model.trained_on_log_target and not (hasattr(model, "simple_rule_head") and model.simple_rule_head):
                    pred = torch.exp(pred) - Constants.DEFAULT_LOG_NORM_EPSILON
            else:
                pred: torch.Tensor = None

            inputs = inputs[:, left_offset:right_offset, :]
            combined = torch.cat([inputs, labels], dim=-1)
            valid_mask = combined.abs().sum(dim=-1) > 1e-8
            inputs: torch.Tensor = inputs[valid_mask]
            labels: torch.Tensor = labels[valid_mask]
            if pred is not None:
                pred = pred[valid_mask]
            if args.justsegtypes is not None:
                type_mask = Utils.tensorMaskForMoveType(inputs, args.justsegtypes, not args.applyandtomovetype)
                inputs = inputs[type_mask]
                labels = labels[type_mask]
                if pred is not None:
                    pred = pred[type_mask]
            else:
                # zmask = inputs[..., -3] > 0.0001
                # inputs = inputs[zmask]
                # labels = labels[zmask]
                # if pred is not None:
                #     pred = pred[type_mask]
                pass

            
            __sources = {"inputs": inputs, "labels": labels}
            if args.m is not None:
                __sources["pred"] = pred

            # X and Y axes selection
            x_tensor: torch.Tensor = __sources[axes_sources["x"]["source"]][..., axes_sources["x"]["index"]]
            y_tensor: torch.Tensor = __sources[axes_sources["y"]["source"]][..., axes_sources["y"]["index"]]

            # Some value operations for specific cases
            if axes_sources["x"]["isTargetSpeed"]:
                x_tensor = x_tensor / 60
            elif axes_sources["x"]["isStartAngle"]:
                x_tensor = x_tensor.rad2deg()

            if axes_sources["y"]["isTargetSpeed"]:
                y_tensor = y_tensor / 60
            elif axes_sources["y"]["isStartAngle"]:
                y_tensor = y_tensor.rad2deg()

            # If the color gradient is based on a value instead of the basic count, handle it
            if axes_sources["c"]["source"] is not None:
                c_tensor: torch.Tensor = __sources[axes_sources["c"]["source"]][..., axes_sources["c"]["index"]]
                if axes_sources["c"]["isTargetSpeed"]:
                    c_tensor = c_tensor / 60
                elif axes_sources["c"]["isStartAngle"]:
                    c_tensor = c_tensor.rad2deg()
            else:
                c_tensor: torch.Tensor = None

            # If there should be operations applied to any of the two axes
            if args.o is not None:
                if axes_sources["xo"]["source"] is not None:
                    xo_tensor: torch.Tensor = __sources[axes_sources["xo"]["source"]][..., axes_sources["xo"]["index"]]
                    if axes_sources["xo"]["isTargetSpeed"]:
                        xo_tensor = xo_tensor / 60
                    elif axes_sources["xo"]["isStartAngle"]:
                        xo_tensor = xo_tensor.rad2deg()
                    x_tensor: torch.Tensor = ops[args.o](x_tensor, xo_tensor)
                if axes_sources["yo"]["source"] is not None:
                    yo_tensor: torch.Tensor = __sources[axes_sources["yo"]["source"]][..., axes_sources["yo"]["index"]]
                    if axes_sources["yo"]["isTargetSpeed"]:
                        yo_tensor = yo_tensor / 60
                    elif axes_sources["yo"]["isStartAngle"]:
                        yo_tensor = yo_tensor.rad2deg()
                    y_tensor: torch.Tensor = ops[args.o](y_tensor, yo_tensor)

            # Some specific scenario bonus processing
            if __process_cruise_speed_reached:
                total_isntrs += len(x_tensor)
                total_instrs_reaches_target_speed += ((x_tensor - y_tensor).abs() < 1.0).sum().item()

            # Actual values sorting into the bins
            x_tensor = x_tensor.flatten()
            y_tensor = y_tensor.flatten()
            x_idx = (
                torch.clamp(x_tensor, -1.0, (args.r + 3) * args.x_spacing)
                .div(args.x_spacing)
                .long()
                .clamp(max=args.r)
            )
            y_idx = (
                torch.clamp(y_tensor, -1.0, (args.r + 3) * args.y_spacing)
                .div(args.y_spacing)
                .long()
                .clamp(max=args.r)
            )
            instr_count.index_put_(
                (y_idx, x_idx),
                torch.ones_like(x_idx, dtype=instr_count.dtype),
                accumulate=True
            )

            # Secondary memory tensor handling, only if required
            if args.color_as_speed_reachability:
                delta_speed: torch.Tensor = torch.abs(inputs[..., __TARGET_SPEED_INDEX] / 60 - labels[..., __CRUISE_SPEED_INDEX])
                is_reached = (delta_speed < 1).flatten()
                chunk_sum.index_put_(
                    (y_idx, x_idx),
                    is_reached.to(chunk_sum.dtype),
                    accumulate=True
                )
            elif args.color_as_smape:
                pred_vals = pred[..., args.pred_c]
                label_vals = labels[..., args.pred_c]
                diff = (pred_vals - label_vals).abs()
                denom = pred_vals.abs() + label_vals.abs()
                smape_terms = torch.where(denom > 0, diff / denom, torch.zeros_like(diff))
                chunk_sum.index_put_(
                    (y_idx, x_idx),
                    smape_terms.flatten().to(chunk_sum.dtype),
                    accumulate=True
                )
            elif c_tensor is not None:
                chunk_sum.index_put_(
                    (y_idx, x_idx),
                    c_tensor.flatten().to(chunk_sum.dtype),
                    accumulate=True
                )
            if second_sum is not None and (i + 1) % FLUSH_EVERY == 0:
                second_sum += chunk_sum
                chunk_sum.zero_()

            # Basic loop logging
            if i % 100 == 0:
                log.eraseLine(verbose_level=1)
                log.debug(f"Batch [{i}/{nb_batch}]")
            if i == 1000:
                temp_time = time.time() - start_time
                batch_time = temp_time / 1000
                tot_time = batch_time * nb_batch
                log.eraseLine(verbose_level=1)
                log.info(f"Estimated finishing time: {datetime.datetime.fromtimestamp(tot_time + start_time).strftime('%Y-%m-%d %H:%M:%S')}")
                log.emptyLines(verbose_level=1)
    elapsed_time = time.time() - start_time
    log.eraseLine(verbose_level=1)

    # Sums the secondary memory tensor
    if second_sum is not None:
        second_sum += chunk_sum

    log.info(f"Iterating done, took {Utils.format_time(elapsed_time)}.")

    # Specific scenario
    if __process_cruise_speed_reached:
        log.info(f"Total number of instructions: {total_isntrs}.")
        log.info(f"Number of instructions that reach their target speed: {total_instrs_reaches_target_speed}.")
        log.info(f"Percentage of instructions with a cruise speed within a 1 mm/s difference of their target speed: {total_instrs_reaches_target_speed * 100 / total_isntrs:.2f}%.")

    # Processes the actual heatmap data
    if args.color_as_speed_reachability or axes_sources["c"]["source"] is not None:
        data = second_sum / instr_count.to(second_sum.dtype)
        if args.color_as_speed_reachability:
            data = data * 100
        elif args.color_as_smape:
            data = data * 200
        heatmap_data: np.ndarray = data.cpu().numpy()[:-1, :-1]
    else:
        heatmap_data: np.ndarray = instr_count.cpu().numpy()[:-1, :-1]

    # I forgot why i put that here, it was too long ago, some sort of min and max for the final plot?
    x_min, x_max = x_ranges[0], x_ranges[-1]
    y_min, y_max = y_ranges[0], y_ranges[-1]

    font = {'size'   : 12}
    plt.rc('font', **font)

    # Actual plotting
    plt.figure(figsize=(6, 3))
    if args.color_as_speed_reachability:
        im = plt.imshow(heatmap_data, origin='lower', aspect='auto', cmap=args.cmap or 'RdYlGn', extent=[x_min, x_max, y_min, y_max], norm=colors.Normalize(vmin=0, vmax=100))
    elif axes_sources["c"]["source"] is not None:
        if args.color_as_smape:
            if args.log_color:
                # Linear below 1%, log from 1% to 200%
                norm = colors.SymLogNorm(linthresh=1.0, linscale=0.5, vmin=0, vmax=200)
            else:
                norm = colors.Normalize(vmin=0, vmax=200)
        elif args.log_color:
            norm = colors.LogNorm(vmin=heatmap_data[heatmap_data > 0].min(), vmax=np.nanmax(heatmap_data))
        else:
            norm = colors.Normalize(vmin=np.nanmin(heatmap_data), vmax=np.nanmax(heatmap_data))
        im = plt.imshow(heatmap_data, origin='lower', aspect='auto', cmap=args.cmap or 'coolwarm', extent=[x_min, x_max, y_min, y_max], norm=norm)
    else:
        im = plt.imshow(heatmap_data, origin='lower', aspect='auto', cmap=args.cmap or 'coolwarm', extent=[x_min, x_max, y_min, y_max], norm=colors.LogNorm(vmin=1, vmax=heatmap_data.max()))
    if args.color_as_speed_reachability:
        plt.colorbar(im, label='Percent of instruction that reach their target speed (%)')
    elif args.color_as_smape:
        cbar = plt.colorbar(im, label=args.c if args.c is not None else 'sMAPE (%)')
        if args.log_color:
            smape_ticks = [0, 1, 5, 10, 50, 100, 200]
            cbar.set_ticks(smape_ticks)
            cbar.set_ticklabels([f"{t}%" for t in smape_ticks])
            cbar.ax.minorticks_off()
    elif args.c is None:
        plt.colorbar(im, label='Instruction Count')
    else:
        plt.colorbar(im, label=args.c)
    plt.xlabel(args.x)
    plt.ylabel(args.y)
    plt.title(args.t)
    plt.grid(True)
    plt.tight_layout(pad=0)
    if args.save_fig is not None:
        filename = Utils.get_next_versioned_filename(f"./figures/{args.save_fig}.pdf")
        plt.savefig(filename, bbox_inches="tight")
        log.info(f"Figure saved at: {filename}")
    plt.show()

if __name__ == "__main__":
    main()
    
"""
End of file.
"""