"""Solutions of the exercises of chapter 66, printed in the text and checked by validate.py."""


def indifferent(a, b, c, d):
    total = a - b - c + d
    return (d - c) / total, (d - b) / total, (a * d - b * c) / total


def best_answers(table, i, j):
    column = [row[j] for row in table]
    return table[i][j] == max(table[i]) and table[i][j] == max(column)


def additive(table):
    mean = lambda numbers: sum(numbers) / len(numbers)
    rows, columns = [mean(r) for r in table], [mean(c) for c in zip(*table)]
    return [[r + c - mean(rows) for c in columns] for r in rows]
