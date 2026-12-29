"""Solutions of the exercises of chapter 18."""


def back_onto_grid(place, atoms):
    width = atoms[1] - atoms[0]
    place = min(max(place, atoms[0]), atoms[-1])
    return [max(0, 1 - abs(place - atom) / width) for atom in atoms]


def level_step(mark, total, level, alpha):
    if total == mark:
        return mark
    return mark + alpha * (level if total > mark else level - 1)


def worst_average(totals, share):
    worst = sorted(totals)[:round(share * len(totals))]
    return sum(worst) / len(worst)
