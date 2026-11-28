import random


def schedule(agents, rounds, seed):
    rng = random.Random(seed)
    return [rng.sample(agents, len(agents)) for _ in range(rounds)]
