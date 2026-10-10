import typer


def train(
    lr: float = 0.3,
):
    print(lr)


if __name__ == "__main__":
    typer.run(train)
