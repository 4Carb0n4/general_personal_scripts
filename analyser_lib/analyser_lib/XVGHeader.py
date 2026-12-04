
def make_labels(
    *,
    title: str = "unkown",
    xlabel: str = "unkown",
    ylabel: str = "unkown",
    legends: list[str] | None = None,
) -> list[str]:
    if legends is None:
        legends = ["unkown"]

    comments = [
        f'@    title "{title}"',
        f'@    xaxis  label "{xlabel}"',
        f'@    yaxis  label "{ylabel}"',
    ]
    for i, legend in enumerate(legends):
        comments.append(f'@ s{i} legend "{legend}"')

    return comments