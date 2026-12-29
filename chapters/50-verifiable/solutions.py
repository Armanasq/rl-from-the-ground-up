"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def last_number_is_right(problem, answer):
    return answer.endswith(".") and answer[:-1].split(",")[-1] == str(sum(problem))


def enough_answers(shares, goal):
    n = 1
    while sum(1 - (1 - p) ** n for p in shares) / len(shares) < goal:
        n += 1
    return n


def pays_off_after(answers_for_training, share, n):
    written = (1 - (1 - share) ** n) / share
    return answers_for_training / (written - 1)
