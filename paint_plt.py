import matplotlib.pyplot as plt
import numpy as np
import re
import argparse
from pathlib import Path
from matplotlib.ticker import AutoMinorLocator

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i','--input', nargs='+', type=str, help='输入文件地址')
    parser.add_argument('-s', '--save', default=False, type=bool)
    parser.add_argument('--style',default=None)
    args = parser.parse_args()
    return args


def get_data(input_path: Path):
    number_data = np.loadtxt(input_path, comments=["#", "@"])
    pic_counts = number_data.shape[1] - 1

    with open(input_path, 'r') as f:
        content: str = f.read()
        match_pattern = {"title": r'.*?\s*title\s*"(.*?)"\n',
                         "xlabel": r'.*?\s*xaxis\s*label\s*"(.*?)"\n',
                         "ylabel": r'.*?\s*yaxis\s*label\s*"(.*?)"\n',
                         "legends": r'.*?\s*s[0-9]*?\s*legend\s*"(.*?)"\n'}

        title = re.findall(match_pattern["title"], content) or ["unknown"]
        x_label = re.findall(match_pattern["xlabel"], content) or ["unknown"]
        y_label = re.findall(match_pattern["ylabel"], content)
        if not y_label:
            y_label = ["unknown" for _i in range(pic_counts)]

        legends = re.findall(match_pattern["legends"], content)
        if not legends:
            legends = ["unknown" for _i in range(pic_counts)]
        if len(legends) >= 2:
            y_label = y_label[0].replace(' ', '').split(",")
        out_labels = {"title": title,
                      "x_label": x_label,
                      "y_label": y_label,
                      "legends": legends}
        return number_data, out_labels


def paint(number_data: np.ndarray, labels: dict,output_dir:Path, save:bool=False,):
    pic_counts = number_data.shape[1] - 1
    n_cols = 2 if pic_counts >= 2 else 1
    n_rows = int(np.ceil((number_data.shape[1] - 1) / 2))
    fig, axs = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 4.5 * n_rows),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    axs = axs.flat

    for i in range(pic_counts):
        axs[i].plot(number_data[:, 0], number_data[:, 1 + i], label=labels["legends"][i])
        axs[i].set_xlabel(labels["x_label"][0])
        if (i + 1) <= len(labels["y_label"]):
            axs[i].set_ylabel(labels["y_label"][i])
        else:
            axs[i].set_ylabel(labels["legends"][i])
        axs[i].tick_params(direction="in")
        axs[i].legend(loc='upper right')

    if len(axs) == 1 and labels["title"] is not None:
        fig.suptitle(labels["title"][0])

    if save:
        save_dir = output_dir.parent / output_dir.stem
        plt.savefig(f"{save_dir}.png", dpi=500)


def main():
    args = get_args()
    if args.style is not None:
        plt.style.use(args.style)
    for f in args.input:
        f = Path(f)
        number_data, labels = get_data(f)
        paint(number_data, labels, f,save=args.save)
    if not args.save:
        plt.show()
    else:
        print("Saved")

if __name__ == "__main__":
    main()
