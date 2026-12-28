"""Writes addl_round.csv (#3769): a record written at an ADDL dose's TIME, where the
computed t0 + k*II rounds below, onto or above it.

Run from this directory: python3 addl_round_gen.py
"""

# (t0, II, k, TIME as written); TIME = t0 + k*II exactly in decimals.
CASES = [
    # fma(k, II, t0) is TIME, where rounding k*II first gives one step below: given
    ("0.2", "8.1", 3, "24.5"),
    # below TIME: given
    ("36.3", "181.1", 1, "217.4"),
    ("0.11", "0.36", 8, "2.99"),
    ("29.7", "137.1", 5, "715.2"),
    # onto TIME, where rounding k*II first gives one step above: given
    ("8.7", "90.9", 7, "645.0"),
    ("3.77", "0.55", 7, "7.62"),
    ("2.24", "10.08", 6, "62.72"),
    ("0.6", "0.2", 3, "1.2"),
    # onto TIME either way
    ("0", "24", 2, "48"),
    # above TIME: due after the records there
    ("2.4", "33.1", 10, "333.4"),
    ("0", "9.82", 11, "108.02"),
    ("1.77", "21.89", 10, "220.67"),
]

# The same after an EVID=4 restart of the clock at 100 h, whose offset can hide the rounding.
RESTARTED = [
    ("0.1", "24.1", 2, "48.3"),  # above TIME
    ("2.4", "33.1", 10, "333.4"),  # above
    ("0.11", "0.36", 8, "2.99"),  # below
    ("36.3", "181.1", 1, "217.4"),  # below
    ("8.7", "90.9", 7, "645.0"),  # onto
]


def main():
    with open("addl_round.csv", "w") as f:
        f.write("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,II,SS,ADDL\n")
        i = 0
        for n, (t0, ii, k, t) in enumerate(CASES + RESTARTED):
            for ss in (0, 1):  # an observation alone, then observations around an SS=1 row
                i += 1
                evid = 1
                if n >= len(CASES):
                    f.write(f"{i},0,.,1,500,2,0,1,0,0,0\n{i},100,1,0,.,2,0,0,0,0,0\n")
                    evid = 4
                f.write(f"{i},{t0},.,{evid},1000,2,0,1,{ii},0,{k + 2}\n")
                f.write(f"{i},{t},1,0,.,2,0,0,0,0,0\n")
                if ss:
                    f.write(f"{i},{t},.,1,100,2,0,1,12,1,0\n")
                    f.write(f"{i},{t},1,0,.,2,0,0,0,0,0\n")
                f.write(f"{i},{float(t) + 1.5 * float(ii):.6f},1,0,.,2,0,0,0,0,0\n")


if __name__ == "__main__":
    main()
