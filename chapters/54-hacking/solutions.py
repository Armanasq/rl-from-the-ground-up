"""One way to solve the exercises of chapter 54."""
from math import ceil, log


def careful_checker(total, answer):
    return answer.endswith(".") and answer[:-1].split(",")[-1] == str(total)


def sample_size(share, sure):
    return ceil(log(1 - sure) / log(1 - share))


def leak_share(score, fresh, memory=1.0):
    return (score - fresh) / (memory - fresh)            # score = leak x memory + (1 - leak) x fresh
