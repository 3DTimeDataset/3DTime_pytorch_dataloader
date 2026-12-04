import sys
import os
import argparse
import time
import datetime
from glob import glob

import torch
import torch.utils.data as td
import numpy as np
sys.path.insert(0,"..")
import Logger
import Utils
import Constants
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from REPET.VectorDataset import VectorDataset
import REPET.UpdateVectors as UV
log = Logger.Logger()

def arguments(parser: argparse.ArgumentParser) -> None:
    """
    Argument definition.
    """
    # Flags
    parser.add_argument('-v', '--verbose', required=False, action='count', default=0, help=f"Verbose level argument, if none specified, verbose level is 0, adds one to the latter for each time this argument is specified")
    parser.add_argument('-q', '--quiet', required=False, action='count', default=0, help=f"Quiet level argument, if none specified, verbose level is 0, subtracts one to the latter for each time this argument is specified")
    parser.add_argument('-b', required=False, default=Constants.DEFAULT_BATCH_SIZE, type=int, metavar="batch_size", help=f"dataloader batch size, default is {Constants.DEFAULT_BATCH_SIZE}")
    parser.add_argument('--bins', dest="num_bins", required=False, default=18, type=int, metavar="num_bins", help="Number of log-spaced bin edges used to group G-code sequences by length, default is 18.")
    parser.add_argument('--progress-every', dest="progress_every", required=False, default=100, type=int, metavar="nb_files", help="Log a progress update every this many files, default is 100.")
    parser.add_argument('--max-seq-len', dest="max_seq_len", required=False, default=None, type=int, metavar="max_seq_len", help="Upper bound (in instructions) used to build length bins up front. Required when using --smape or --mean-var. A rough estimate (e.g. from a prior default-mode run) is fine.")
    parser.add_argument('--max-error-pct', dest="max_error_pct", required=False, default=1e5, type=float, metavar="max_error_pct", help="Sanity cap (in percent) on individual sequence PE / instruction sAPE values: anything above this is dropped before it can skew a mean/variance or a boxplot. Default is 1e5 (100000%%).")

    # Plot mode: mutually exclusive, default is the sequence-level PE boxplot.
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--smape', action='store_true', help="Plot boxplots of individual instruction sAPE, still grouped by the length of the G-code sequence each instruction belongs to. WARNING: unlike the default and --mean-var modes, this keeps every individual instruction's sAPE value in memory (bounded per bin, not per file), so memory scales with the total number of instructions in the dataset.")
    mode_group.add_argument('--mean-var', dest="mean_var", action='store_true', help="Instead of boxplots, plot the mean and standard deviation of the sequence-level PE for each length bin.")

    # Plot details
    parser.add_argument('--show-means', dest="show_means", action='store_true', default=False, help=f"(False by default) Add to show box plot means")
    parser.add_argument('--linthresh', dest="linthresh", required=False, default=None, type=float, metavar="linthresh", help="Only used in --mean-var mode. If this flag is set to a value, makes the left Y axis symetric log scale: linear within [-linthresh, +linthresh], logarithmic beyond it in both directions.")

    # Required arguments
    parser.add_argument("-m", dest="model_path", metavar="model_path", type=str, required=True, help="Path to the trained model.")
    parser.add_argument('-d', dest="dataset_path", metavar="dataset_path", type=str, required=True, help=f"Path to the dataset to use, either a folder of DAT files or a single one.")

    # Optional output argument
    parser.add_argument('-o', dest="output_path", required=False, default="./results/", metavar="output_dir", type=str, help="Directory in which the resulting plot PDF will be saved, default is './results/' (will not save if 'None').")

def parse(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """
    Parses the given arguments and check their integrity
    """
    args = parser.parse_args()
    if (not os.path.isdir(args.dataset_path)) and (not os.path.isfile(args.dataset_path)):
        log.error("The given path does not exist.", 1)
    if args.b < 0:
        log.error(f"Invalid batch size: {args.b}", 1)
    if not os.path.isfile(args.model_path):
        log.error(f"The given model file path does not exist: {args.model_path}.", 1)
    if args.num_bins < 2:
        log.error(f"Invalid number of bins: {args.num_bins}, must be at least 2.", 1)
    if (args.smape or args.mean_var) and args.max_seq_len is None:
        log.error("--max-seq-len is required when using --smape or --mean-var.", 1)
    if args.max_seq_len is not None and args.max_seq_len < 2:
        log.error(f"Invalid --max-seq-len: {args.max_seq_len}, must be at least 2.", 1)
    if args.max_error_pct <= 0:
        log.error(f"Invalid --max-error-pct: {args.max_error_pct}, must be strictly positive.", 1)
    if args.linthresh is not None and args.linthresh <= 0:
        log.error(f"Invalid --linthresh: {args.linthresh}, must be strictly positive.", 1)
    return args

def binIndices(lengths: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """
    Maps each value in `lengths` to a bin index k such that bins[k] <= value < bins[k+1],
    clipping anything outside [bins[0], bins[-1]) into the nearest edge bin.
    """
    idx = np.searchsorted(bins, lengths, side='right') - 1
    return np.clip(idx, 0, len(bins) - 2)

def sanitizeErrors(values: np.ndarray, max_value: float) -> tuple[np.ndarray, int, int]:
    """
    Catches anything NaN, infinite signals numerical corruption upstream (e.g. a NaN/Inf
    prediction that slipped past the earlier guards). Separately, a finite but extreme
    value can occur legitimately when a sequence's true duration sum is extremely close
    to zero: the (asymmetric) sequence-level PE formula has no protection against that
    the way the (symmetric) instruction-level sAPE formula does, so it is capped here too.

    Returns a boolean mask of the entries to keep, plus the count of invalid
    (NaN/Inf/negative) and extreme (finite but above max_value) entries found.
    """
    finite = np.isfinite(values)
    nb_invalid = int(values.shape[0] - finite.sum())
    extreme = finite & (np.abs(values) > max_value)
    nb_extreme = int(extreme.sum())
    keep = finite & ~extreme
    return keep, nb_invalid, nb_extreme


def processFile(
        model: torch.nn.Module,
        file_path: str,
        epsilon: float,
        batch_size: int,
        log: Logger.Logger,
        mode: str,
        bins: np.ndarray | None = None,
        max_error_pct: float = 1e5
        ) -> tuple[np.ndarray, np.ndarray, int, float, list, int, int, int]:
    """
    Processes a single G-code file with a dedicated, file-scoped VectorDataset so that
    memory usage stays bounded to that single file, regardless of overall dataset size.

    Parameters:
    - model:        a trained prediction model to run predictions with
    - file_path:    path to a single G-code (.dat) file
    - epsilon:      threshold used both to detect padded label positions and to detect
                    a start velocity of ~0 (G-code sequence boundary)
    - batch_size:   dataloader batch size for this file
    - log:          shared Logger instance
    - mode:         one of "sequence", "smape", "mean_var"
    - bins:         fixed, precomputed length bin edges (required for "smape" and "mean_var")

    Returns:
    - sequence_lengths: np.ndarray[int64] of every complete G-code sequence's length found in this file
    - sequence_mapes:   np.ndarray[float64] of the sum-of-duration PE (%) of each of those sequences
    - nb_instr:         number of valid (non-padded) instructions processed in this file
    - build_time:       dataset construction time for this file, in seconds
    - extra:            mode-dependent per-bin data for this file (see below), [] for mode == "sequence"
                        - "smape":    list of length len(bins)-1, each entry either None or an np.ndarray
                                      of individual instruction sAPE (%) values falling in that bin
                        - "mean_var": list of length len(bins)-1, each entry a (count, mean, M2) tuple
                                      for this file's sequence MAPEs falling in that bin
    - overflow:         number of sequences (mean_var) or instructions (smape) whose sequence length
                        was >= bins[-1] and got clipped into the last bin; 0 for mode == "sequence"
    - nb_invalid:       number of NaN/infinite/negative error values dropped before use (sequence-level
                        PE for "sequence"/"mean_var", instruction-level sAPE for "smape")
    - nb_extreme:       number of finite error values above max_error_pct dropped before use, same
                        granularity as nb_invalid
    """
    start_time = time.time()
    dataset = VectorDataset(file_path, model.nbInstrPerSample, Constants.DEFAULT_INPUT_SIZE, Constants.DEFAULT_LABEL_SIZE,
                            model.left_offset, model.right_offset, model.device, log=log, masked_inputs=UV.SELECTED_INPUTS,
                            masked_labels=UV.SELECTED_LABELS, append_input_vectors=UV.UPDATING_FUNCTIONS, includeUnchangedVectors=True)
    build_time = time.time() - start_time
    dl = td.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    true_duration_chunks = []
    pred_duration_chunks = []
    velocity_chunks = []

    with torch.no_grad():
        for batch in dl:
            data: torch.Tensor = batch[0]
            labels: torch.Tensor = batch[1]
            baseLabels: torch.Tensor = batch[3]
            output: torch.Tensor = model(data)

            if model.trained_on_log_target and not (hasattr(model, "simple_rule_head") and model.simple_rule_head):
                output = torch.exp(output) - Constants.DEFAULT_LOG_NORM_EPSILON
            invalid = output[..., 0].isnan().logical_or(output[..., 0].isinf())
            if invalid.any():
                log.eraseLine(verbose_level=1)
                log.alert(f"File {file_path}: detected either a NaN or an infinite value prediction!")
                log.emptyLines(verbose_level=1)
                b_idx, t_idx = invalid.nonzero(as_tuple=True)
                output[b_idx, t_idx, 0] = 0
            if UV.SELECTED_LABELS is None or 0 in UV.SELECTED_LABELS or model.simple_rule_head:
                too_high = output[..., 0] > 10 * Constants.MEASURED_MAXIMUM_INSTR_TOTAL_TIME
                if too_high.any():
                    log.eraseLine(verbose_level=1)
                    log.alert(f"File {file_path}: detected a predicted total instruction duration 10 times above the measured dataset maximum!")
                    log.emptyLines(verbose_level=1)
                    b_idx, t_idx = too_high.nonzero(as_tuple=True)
                    output[b_idx, t_idx, 0] = 0

            # Valid (non-padded) label positions per sample: padding is signalled by a duration of ~0.
            valid_mask = labels[..., 0] > epsilon
            for b in range(labels.size(0)):
                valid_len = int(valid_mask[b].sum().item())
                if valid_len == 0:
                    continue
                true_duration_chunks.append(baseLabels[b, :valid_len, 0])
                pred_duration_chunks.append(output[b, :valid_len, 0])
                velocity_chunks.append(baseLabels[b, :valid_len, 1])

    if len(true_duration_chunks) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 0, build_time, [], 0, 0, 0

    true_durations = torch.cat(true_duration_chunks).double()
    pred_durations = torch.cat(pred_duration_chunks).double()
    velocities = torch.cat(velocity_chunks).double()

    boundaries = torch.nonzero(velocities <= epsilon, as_tuple=True)[0]
    if boundaries.numel() == 0 or boundaries[0].item() != 0:
        boundaries = torch.cat([torch.zeros(1, dtype=boundaries.dtype, device=boundaries.device), boundaries])
    seq_starts = boundaries
    seq_ends = torch.cat([boundaries[1:], torch.tensor([velocities.shape[0]], dtype=boundaries.dtype, device=boundaries.device)])

    sequence_lengths = seq_ends - seq_starts
    keep = sequence_lengths > 0
    seq_starts = seq_starts[keep]
    seq_ends = seq_ends[keep]
    sequence_lengths = sequence_lengths[keep]

    zero = torch.zeros(1, dtype=true_durations.dtype, device=true_durations.device)
    cum_true = torch.cat([zero, torch.cumsum(true_durations, dim=0)])
    cum_pred = torch.cat([zero, torch.cumsum(pred_durations, dim=0)])
    true_sums = cum_true[seq_ends] - cum_true[seq_starts]
    pred_sums = cum_pred[seq_ends] - cum_pred[seq_starts]

    sequence_mpes = 100.0 * ((pred_sums - true_sums) / torch.clamp(true_sums, min=epsilon))
    #sequence_mapes = 100.0 * torch.abs(pred_sums - true_sums) / torch.clamp(true_sums, min=epsilon)

    sequence_lengths = sequence_lengths.cpu().numpy().astype(np.int64)
    sequence_mpes = sequence_mpes.cpu().numpy()

    # Invalid values handling
    sequence_lengths_full = sequence_lengths
    seq_keep, nb_invalid, nb_extreme = sanitizeErrors(sequence_mpes, max_error_pct)
    sequence_lengths = sequence_lengths[seq_keep]
    sequence_mpes = sequence_mpes[seq_keep]

    extra = []
    overflow = 0
    if mode == "smape":
        num = torch.abs(pred_durations - true_durations)
        den = (torch.abs(pred_durations) + torch.abs(true_durations)) / 2
        sape = torch.where(den < epsilon, torch.zeros_like(den), num / den) * 100.0
        sape = sape.cpu().numpy()

        # Invalid values handling
        instr_seq_length = np.repeat(sequence_lengths_full, sequence_lengths_full)
        sape_keep, nb_invalid, nb_extreme = sanitizeErrors(sape, max_error_pct)
        sape = sape[sape_keep]
        instr_seq_length = instr_seq_length[sape_keep]

        bin_idx = binIndices(instr_seq_length, bins)
        overflow = int((instr_seq_length >= bins[-1]).sum())
        for k in range(len(bins) - 1):
            mask = bin_idx == k
            extra.append(sape[mask] if np.any(mask) else None)
    elif mode == "mean_var":
        bin_idx = binIndices(sequence_lengths, bins)
        overflow = int((sequence_lengths >= bins[-1]).sum())
        for k in range(len(bins) - 1):
            vals = sequence_mpes[bin_idx == k]
            if vals.size == 0:
                extra.append((0, 0.0, 0.0))
            else:
                m = float(vals.mean())
                extra.append((int(vals.size), m, float(((vals - m) ** 2).sum())))

    return sequence_lengths, sequence_mpes, int(velocities.shape[0]), build_time, extra, overflow, nb_invalid, nb_extreme

def mergeMeanVar(count_a: float, mean_a: float, M2_a: float, count_b: float, mean_b: float, M2_b: float) -> tuple[float, float, float]:
    """
    Chan's parallel-variance merge: combines running aggregate (count_a, mean_a, M2_a) with a new
    chunk's (count_b, mean_b, M2_b) into a single updated aggregate, without ever needing the
    underlying individual values.
    """
    if count_b == 0:
        return count_a, mean_a, M2_a
    new_count = count_a + count_b
    delta = mean_b - mean_a
    new_mean = mean_a + delta * count_b / new_count
    new_M2 = M2_a + M2_b + (delta ** 2) * count_a * count_b / new_count
    return new_count, new_mean, new_M2

def main() -> None:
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
    log = Logger.Logger(verbose_level=verbose_level)

    mode = "smape" if args.smape else ("mean_var" if args.mean_var else "sequence")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model, _, _, _ = Utils.parseModelArchitecture(args.model_path, device, torch.float32, 0.0, 1, log, True)
    model.eval()
    model.summary()
    log.info(f"Selected input vector indexes: {UV.SELECTED_INPUTS} (if None, all are retained)")
    log.info(f"Selected label vector indexes: {UV.SELECTED_LABELS} (if None, all are retained)")
    funcs = ", ".join([f.__name__ for f in UV.UPDATING_FUNCTIONS])
    log.info(f"Used input vector updating functions: {funcs}")
    log.emptyLines()

    epsilon = Constants.DEFAULT_DIVISION_BY_ZERO_EPSILON

    # For "smape" and "mean_var", the length bins are fixed up front from --max-seq-len so both
    # modes can accumulate in a single streaming pass, without ever needing a first pass over the
    # whole (~100k file) dataset just to learn the true maximum sequence length.
    bins = None
    bin_labels = None
    if mode in ("smape", "mean_var"):
        bins = np.logspace(0, np.log10(args.max_seq_len), args.num_bins)
        bin_labels = [f"{int(lo)}-{int(hi)}" for lo, hi in zip(bins[:-1], bins[1:])]
        if mode == "smape":
            log.warning("--smape keeps every individual instruction's sAPE value in memory (grouped by bin); memory usage scales with the total number of instructions in the dataset.")

    # Enumerate files up front (single file, or every .dat file under a directory), then
    # process them one at a time: each file gets its own small, short-lived VectorDataset,
    # so peak memory stays bounded to a single file rather than the whole (~100k file,
    # multi-billion instruction) corpus.
    if os.path.isfile(args.dataset_path):
        filenames = [args.dataset_path]
    else:
        pattern = f"{args.dataset_path}/**/*.dat"
        filenames = glob(pattern, recursive=True)
        if len(filenames) == 0:
            log.error(f"No .dat files found in {args.dataset_path}.", 1)
    log.info(f"Found {len(filenames)} file(s) to process.")

    # Mode-dependent accumulators.
    if mode == "sequence":
        length_chunks = []
        mpe_chunks = []
    elif mode == "smape":
        bin_sape_chunks = [[] for _ in range(len(bins) - 1)]
    else:  # mean_var
        bin_count = np.zeros(len(bins) - 1, dtype=np.float64)
        bin_mean = np.zeros(len(bins) - 1, dtype=np.float64)
        bin_M2 = np.zeros(len(bins) - 1, dtype=np.float64)

    total_instr = 0
    total_overflow = 0
    total_invalid = 0
    total_extreme = 0
    nb_failed = 0

    start_time = time.time()
    log.emptyLines(verbose_level=1)
    for i, file_path in enumerate(filenames):
        if i % args.progress_every == 0:
            log.eraseLine(verbose_level=1)
            log.debug(f"Processing file [{i}/{len(filenames)}] {file_path} ...")
        try:
            lengths, mpes, nb_instr, _, extra, overflow, nb_invalid, nb_extreme = processFile(model, file_path, epsilon, args.b, log, mode, bins, args.max_error_pct)
        except BaseException as e:
            log.eraseLine(verbose_level=1)
            log.warning(f"Could not process {file_path}", e)
            log.emptyLines(verbose_level=1)
            nb_failed += 1
            continue

        total_instr += nb_instr
        total_overflow += overflow
        total_invalid += nb_invalid
        total_extreme += nb_extreme

        if mode == "sequence":
            if lengths.shape[0] > 0:
                length_chunks.append(lengths)
                mpe_chunks.append(mpes)
        elif mode == "smape":
            for k, vals in enumerate(extra):
                if vals is not None and vals.size > 0:
                    bin_sape_chunks[k].append(vals)
        else:  # mean_var
            for k, (count_b, mean_b, M2_b) in enumerate(extra):
                bin_count[k], bin_mean[k], bin_M2[k] = mergeMeanVar(bin_count[k], bin_mean[k], bin_M2[k], count_b, mean_b, M2_b)

        if i == args.progress_every * 10:
            file_time = (time.time() - start_time) / (args.progress_every * 10)
            tot_time = file_time * len(filenames)
            log.eraseLine(verbose_level=1)
            log.info(f"Estimated finishing time: {datetime.datetime.fromtimestamp(tot_time + start_time).strftime('%Y-%m-%d %H:%M:%S')}")
            log.emptyLines(verbose_level=1)
    elapsed_time = time.time() - start_time
    log.eraseLine(verbose_level=1)
    log.info(f"Done. Processed {len(filenames) - nb_failed}/{len(filenames)} files ({total_instr} instructions), took {Utils.format_time(elapsed_time)}.")
    if nb_failed > 0:
        log.warning(f"{nb_failed} file(s) could not be processed, see warnings above.")
    if total_overflow > 0:
        unit = "instruction(s)" if mode == "smape" else "sequence(s)"
        log.warning(f"{total_overflow} {unit} exceeded --max-seq-len={args.max_seq_len} and were clipped into the last bin; "
                    f"consider re-running with a higher --max-seq-len for a more accurate last bin.")
    if total_invalid > 0 or total_extreme > 0:
        unit = "instruction(s)" if mode == "smape" else "sequence(s)"
        metric = "sAPE" if mode == "smape" else "PE"
        log.warning(f"{total_invalid} {unit} had a NaN/infinite/negative {metric} and {total_extreme} {unit} exceeded --max-error-pct={args.max_error_pct} (often from a near-zero true duration sum); both were dropped before computing means/variances/boxplots.")

    fig, ax1 = plt.subplots(figsize=(7, 4))

    if mode == "sequence":
        if len(length_chunks) == 0:
            log.error("No valid G-code sequences were found.", 1)
        sequence_lengths = np.concatenate(length_chunks)
        sequence_mpes = np.concatenate(mpe_chunks)

        nb_sequences = sequence_lengths.shape[0]
        min_seq_len = int(sequence_lengths.min())
        max_seq_len = int(sequence_lengths.max())
        mean_seq_len = float(sequence_lengths.mean())
        stdev_seq_len = float(sequence_lengths.std(ddof=1)) if nb_sequences > 1 else 0.0
        log.info(f"Found {nb_sequences} G-code sequences.")
        log.info(f"Sequence length: min={min_seq_len}, max={max_seq_len}, mean={mean_seq_len:.2f}, stdev={stdev_seq_len:.2f}")

        if max_seq_len < 2:
            log.error("Not enough variation in G-code sequence lengths to build length bins.", 1)
        
        lower_bins = np.logspace(0, np.log10(100), args.num_bins // 5 + 1)
        middle_bins = np.logspace(np.log10(100), np.log10(1000), args.num_bins // 3 + 1)
        upper_bins = np.logspace(np.log10(1000), np.log10(max_seq_len), args.num_bins - (args.num_bins // 5 + args.num_bins // 3) + 1)
        seq_bins = np.concatenate([lower_bins[:-1], middle_bins[:-1], upper_bins])
        groups = []
        counts = []
        used_labels = []
        for lo, hi in zip(seq_bins[:-1], seq_bins[1:]):
            idx = (sequence_lengths >= lo) & (sequence_lengths < hi)
            vals = sequence_mpes[idx]
            if len(vals) == 0:
                continue
            groups.append(vals)
            counts.append(len(vals))
            used_labels.append(f"{int(lo)}-{int(hi)}")
        # Make sure the very last sequence length (== max_seq_len) is not dropped by the
        # half-open upper bin edge.
        last_idx = sequence_lengths == max_seq_len
        if last_idx.any() and (not groups or used_labels[-1] != f"{int(seq_bins[-2])}-{int(seq_bins[-1])}"):
            vals = sequence_mpes[last_idx]
            groups.append(vals)
            counts.append(len(vals))
            used_labels.append(f"{int(seq_bins[-2])}-{int(seq_bins[-1])}")

        meanprops = dict(marker='D', markeredgecolor='black', markerfacecolor='green')
        ax1.boxplot(groups, showmeans=args.show_means, meanprops=meanprops, showfliers=False)
        ax1.set_ylabel("Sequence duration PE (%)")
        count_label = "Number of sequences (log scale)"
        out_name = f"sequencePE_{model.getFilename()}.pdf"

    elif mode == "smape":
        groups = []
        counts = []
        used_labels = []
        for k, label in enumerate(bin_labels):
            if not bin_sape_chunks[k]:
                continue
            vals = np.concatenate(bin_sape_chunks[k])
            groups.append(vals)
            counts.append(vals.shape[0])
            used_labels.append(label)
        if len(groups) == 0:
            log.error("No instruction sAPE values were found in any bin.", 1)

        meanprops = dict(marker='D', markeredgecolor='black', markerfacecolor='green')
        ax1.boxplot(groups, showmeans=True, meanprops=meanprops, showfliers=False)
        ax1.set_ylabel("Instruction duration sAPE (%)")
        count_label = "Number of instructions (log scale)"
        out_name = f"instructionSAPE_{model.getFilename()}.pdf"

    else:  # mean_var
        valid = bin_count > 0
        if not np.any(valid):
            log.error("No sequence PE values were found in any bin.", 1)
        means = bin_mean[valid]
        variances = np.where(bin_count[valid] > 1, bin_M2[valid] / np.maximum(bin_count[valid] - 1, 1), 0.0)
        stdevs = np.sqrt(variances)
        counts = bin_count[valid].astype(np.int64)
        used_labels = [bin_labels[k] for k in range(len(bin_labels)) if valid[k]]

        x = range(1, len(used_labels) + 1)
        ax1.errorbar(x, means, yerr=stdevs, fmt='o', capsize=4, ecolor='gray', color='green', markersize=5)
        ax1.set_xticks(list(x))
        ax1.set_xticklabels(used_labels, rotation=45, ha="right")
        ax1.set_ylabel("Sequence duration PE (%), mean ± std")
        if args.linthresh is not None:
            linthresh = args.linthresh
            ax1.set_yscale("symlog", linthresh=linthresh)

        count_label = "Number of sequences (log scale)"
        out_name = f"sequencePE_meanVar_{model.getFilename()}.pdf"

    if mode != "mean_var":
        ax1.set_xticks(range(1, len(used_labels) + 1))
        ax1.set_xticklabels(used_labels, rotation=45, ha="right")
    ax1.set_xlabel("Sequence length (instructions)")
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.plot(range(1, len(used_labels) + 1), counts, color="red", marker="o")
    ax2.set_ylabel(count_label)
    ax2.set_yscale("log")
    ax2.spines['right'].set_color('red')
    ax2.spines['right'].set_linewidth(2)

    plt.tight_layout()

    if args.output_path != "None":
        if not os.path.isdir(args.output_path):
            os.makedirs(args.output_path)
        out_file = Utils.get_next_versioned_filename(os.path.join(args.output_path, out_name))
        fig.savefig(out_file, format="pdf")
        log.info(f"Saved plot to {out_file}")
    plt.close(fig)

if __name__ == "__main__":
    main()

"""
End of file.
"""