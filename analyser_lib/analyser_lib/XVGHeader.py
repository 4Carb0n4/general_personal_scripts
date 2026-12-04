
def make_labels(
    *,
    title: str = "unknown",
    xlabel: str = "unknown",
    ylabel: str = "unknown",
    legends: list[str] | None = None,
) -> list[str]:
    if legends is None:
        legends = ["unknown"]

    comments = [
        f'@    title "{title}"',
        f'@    xaxis  label "{xlabel}"',
        f'@    yaxis  label "{ylabel}"',
    ]
    for i, legend in enumerate(legends):
        comments.append(f'@ s{i} legend "{legend}"')

    return comments