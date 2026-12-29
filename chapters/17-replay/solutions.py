"""Solutions of exercise 4 of chapter 17."""


def chances(errors, kappa, floor):
    p = [(abs(e) + floor) ** kappa for e in errors]
    return [x / sum(p) for x in p]


def weights(chance, beta):
    w = [(len(chance) * c) ** -beta for c in chance]
    return [x / max(w) for x in w]


def find(node, draw):
    i, leaves = 1, len(node) // 2
    while i < leaves:
        i = 2 * i
        if draw >= node[i]:
            draw, i = draw - node[i], i + 1
    return i - leaves
