import matplotlib.pyplot as plt
import numpy as np
import re
import argparse
from pathlib import Path
from matplotlib.ticker import AutoMinorLocator


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', nargs='+', type=str, help='输入文件地址')
    parser.add_argument('-s', '--save', default=False, action="store_true")
    parser.add_argument('-p', '--plot', help='图样式', type=str, default='plot')
    parser.add_argument('--style', default=None)
    parser.add_argument('-o', '--output', type=str)
    parser.add_argument('--xlim', default=None, type=str)
    parser.add_argument('--ylim', default=None, type=str)
    parser.add_argument('-u', '--usage', choices=['together', 'separate'],
                        default='separate')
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


def paint(number_data: np.ndarray, labels: dict, plot: str):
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
        plot_way = getattr(axs[i], plot)
        plot_way(number_data[:, 0], number_data[:, 1 + i],
                 label=labels["legends"][i], marker='o', markersize=5)
        axs[i].set_xlabel(labels["x_label"][0])
        if (i + 1) <= len(labels["y_label"]):
            axs[i].set_ylabel(labels["y_label"][i])
        else:
            axs[i].set_ylabel(labels["legends"][i])
        axs[i].tick_params(direction="in")
        axs[i].legend(loc='upper right')

    if len(axs) == 1 and labels["title"] is not None:
        fig.suptitle(labels["title"][0])

    return fig, axs


def paint_together(number_data: list[np.ndarray], labels: list[dict], plot: str):
    fig, ax = plt.subplots()
    plot_way = getattr(ax, plot)
    for i, n in enumerate(number_data):
        plot_way(n[:, 0], n[:, 1],
                 label=labels[i]["legends"][0], marker='o', markersize=5)
    ax.set_xlabel(labels[0]["x_label"][0])
    ax.set_ylabel(labels[0]["y_label"][0])
    ax.tick_params(direction="in")
    ax.legend(loc='upper right')
    return fig, ax


def get_params(*, xlim, ylim) -> dict:
    def get_lim(lim: str | None):
        if lim is None:
            return None, None
        parts = lim.split(",")
        if len(parts) == 1:
            parts.append('')
        if len(parts) != 2:
            raise ValueError(f"Too many values for xlim or ylim: {lim}")
        parts = tuple(float(i) if i != '' else None for i in parts)
        return parts

    params = {"xlim": get_lim(xlim), "ylim": get_lim(ylim)}
    return params


def fig_setting(fig, axs, params: dict):
    for i_ax in axs:
        i_ax.set_xlim(params["xlim"])
        i_ax.set_ylim(params["ylim"])


def main():
    args = get_args()

    if args.style is not None:
        plt.style.use(args.style)

    if args.usage == 'separate':
        for f in args.input:
            f = Path(f)
            number_data, labels = get_data(f)

            fig, axs = paint(number_data, labels, args.plot)
            params = get_params(xlim=args.xlim, ylim=args.ylim)
            fig_setting(fig, axs, params)

    else:  # args.usage == 'together'
        number_data, labels = [], []
        for f in args.input:
            f = Path(f)
            _nd, _lab = get_data(f)
            number_data.append(_nd)
            labels.append(_lab)

        fig, ax = paint_together(number_data, labels, args.plot)
        params = get_params(xlim=args.xlim, ylim=args.ylim)
        ax.set_xlim(params["xlim"])
        ax.set_ylim(params["ylim"])

    out_dir = Path(args.output or args.input[0])
    if args.save:
        plt.savefig(out_dir, dpi=500)

    if not args.save:
        plt.show()
    else:
        print("Saved")


if __name__ == "__main__":
    main()
