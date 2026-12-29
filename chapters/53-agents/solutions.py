"""One way to solve the exercises of chapter 53."""
import re


def worth_asking(able, price, fails):
    return (1 - fails) * (1 - able) > price


def who_wrote(text, question):
    answer = re.sub(r"\?<\d*>", lambda call: "w" + "t" * (len(call[0]) - 1), text[len(question):], count=3)
    return "q" * len(question) + re.sub(r"[^wt]", "w", answer)


def credit_of_run(pay, wrote):
    return [sum(pay[t:]) if w == "w" else 0 for t, w in enumerate(wrote)]
