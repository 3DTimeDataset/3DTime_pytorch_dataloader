from pathlib import Path
import sys
try:
    from Logger import *
    import Utils
except:
    sys.path.insert(0,"..")
    from Logger import *
    import Utils
log = Logger(writesLog=False)
import os
import re
import argparse
import pandas as pd
import matplotlib.pyplot as plt

def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--save_fig', default=None, type=str, required=False, \
                         help=f"Add this flag to save the figure as .pgf instead of displaying it, flag value indicates the name for the figure file.")
    parser.add_argument('-f', required=True, metavar="PATH", type=str, help=f"path to the folder containing the CSV files")
    parser.add_argument('-p', required=False, metavar="STR", type=str, default="", help=f"prefix to put before the extracted number from file names")
    parser.add_argument('-s', required=False, metavar="STR", type=str, default="", help=f"suffix to put before the extracted number from file names")

def parse(parser: argparse.ArgumentParser) -> argparse.Namespace:
    args = parser.parse_args()
    if not (os.path.isdir(args.f)):
        log.error(f"The given file {args.f} does not exist.", 1)
    return args

def get_file_number(file: Path) -> int:
    match = re.search(r'_(\d+)', file.name)
    if match is None:
        log.error(f"Could not find a number in filename " f"{file.name}.", 1)
    return int(match.group(1))

def main() -> None:
    parser = argparse.ArgumentParser()
    arguments(parser)
    args = parse(parser)

    files = list(Path(args.f).glob("**/*.csv"))
    files.sort(key=get_file_number)

    csvs = [pd.read_csv(file) for file in files]

    y_min = min(min(csv["Train loss"].min(), csv["Eval loss"].min()) for csv in csvs)
    y_max = max(max(csv["Train loss"].max(), csv["Eval loss"].max()) for csv in csvs)
    margin = 0.02 * (y_max - y_min)
    y_min -= margin
    y_max += margin

    fig, axes = plt.subplots(1, len(files), figsize=(11, 4.5), sharey=True)

    if len(files) == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(csvs[i]["Epoch"], csvs[i]["Train loss"], linestyle="-", color="b", label=f"{'Train loss' if i == 0 else ''}")
        ax.plot(csvs[i]["Epoch"], csvs[i]["Eval loss"], linestyle="-", color="r", label=f"{'Validation loss' if i == 0 else ''}")
        number = get_file_number(files[i])
        ax.set_title(f"{args.p}{number}{args.s}", pad=8, fontsize=11)
        ax.set_ylim(y_min, y_max)
        ax.grid(linestyle="--", linewidth=0.5)
        ax.set_xlabel("Epoch")
        if i == 0:
            ax.set_ylabel("Loss")
        else:
            ax.tick_params(axis="y", labelleft=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(pad=0, rect=(0, 0.14, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), frameon=False)
    if args.save_fig is not None:
        os.makedirs(f"../figures/{os.path.split(args.save_fig)[0]}", exist_ok=True)
        filename = Utils.get_next_versioned_filename(f"../figures/{args.save_fig}.pdf")
        fig.savefig(filename, bbox_inches="tight")
        log.info(f"Figure saved at: {filename}")
    plt.show()
    
if __name__ == "__main__":
    main()
    
"""
End of file.
"""