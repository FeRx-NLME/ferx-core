"""Writes addl_ss1.csv (#3762): an SS=1 record inside a running ADDL train.

Run from this directory: python3 addl_ss1_gen.py
"""

OBS = [25, 29.5, 31.5, 33.5, 37, 45, 49.5, 53, 58.5, 75, 99]


def dose(t, amt, cmt=2, rate=0, ii=0, ss=0, addl=0, lag=0, evid=1):
    return (t, evid, amt, cmt, rate, ii, ss, addl, lag)


def train(t=0, amt=1000, ii=24, addl=4, **k):
    return dose(t, amt, ii=ii, addl=addl, **k)


def ss(t=30, amt=100, ii=12, **k):
    return dose(t, amt, ii=ii, ss=1, **k)


ARMS = {
    1: [train(), ss()],  # the issue's example
    2: [train(), ss(48)],  # on an additional dose's time
    3: [train(7), ss(lag=3)],  # due 31: after the record, before the SS dose arrives
    4: [train(4, lag=5), ss()],  # due 28, arrives 33
    5: [train(4, lag=5), ss(lag=5)],  # due 28, arrives 33, the SS dose at 35
    6: [train(lag=2), ss(48)],  # due 48 with the record, arrives 50
    7: [train(cmt=1), ss()],  # depot train, central SS
    8: [train(), ss(cmt=1)],  # central train, depot SS
    9: [train(rate=50), ss()],  # infusion 24-44 running at the record
    10: [train(rate=50), ss(cmt=1)],  # the same, SS into the depot
    11: [train(rate=100, t=4, lag=5), ss()],  # infusion due 28, window 33-43
    12: [train(), train(6, cmt=1, ii=12, addl=8), ss()],  # two trains
    13: [train(ss=1), ss(addl=3)],  # an SS train; the second SS row's own train goes on
    14: [train(), ss(rate=50)],  # SS infusion
    15: [train(30), ss()],  # train row before a co-timed SS row
    16: [ss(), train(30)],  # train row after it: kept
    17: [ss(), train(35)],  # a train that starts later: kept
    18: [dose(30, 1000), ss()],  # explicit dose row before a co-timed SS row
    19: [ss(), dose(30, 1000)],  # and after it
    20: [dose(28, 1000, lag=5), ss()],  # explicit dose in flight (arrives 33)
    21: [train(), dose(30, 100)],  # control: no SS row, the train goes on
    22: [train(), ss()],  # as 1, then EVID=4 at a restarted TIME 0
    # Observations at the SS=1 TIME, before and after its row, on an additional dose:
    23: [train(), ss(48)],
    24: [train(), dose(48, 0, evid=2), ss(48)],  # and an EVID=2 row ahead of both
    25: [train(lag=2), ss(48)],
    26: [train(rate=50), ss(48)],
}
TIED = (23, 24, 25, 26)


def main():
    with open("addl_ss1.csv", "w") as f:
        f.write("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,II,SS,ADDL,LAGC\n")

        def write(i, doses, obs):
            rows = [(d[0], 2 if i in TIED and d[6] else 0, k, d) for k, d in enumerate(doses)]
            rows += [(t, 3, 0, None) for t in obs]
            if i in TIED:
                rows += [(48, 1, 0, None), (48, 3, 0, None)]
            lag = doses[0][8]
            for t, _, _, d in sorted(rows, key=lambda r: r[:3]):
                if d:
                    lag = d[8]
                    f.write(f"{i},{t},.,{d[1]},{d[2]},{d[3]},{d[4]},1,{d[5]},{d[6]},{d[7]},{lag}\n")
                else:
                    f.write(f"{i},{t},1,0,.,2,0,0,0,0,0,{lag}\n")

        for i, doses in ARMS.items():
            write(i, doses, OBS)
            if i == 22:
                write(i, [dose(0, 500, evid=4)], [1, 5, 30, 50])


if __name__ == "__main__":
    main()
