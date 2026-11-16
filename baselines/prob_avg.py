"""Probability averaging of the SLO model and the OCT model (same architecture). Usage: python prob_avg.py ARCH"""
import sys

import numpy as np

import common

arch = sys.argv[1]
s = np.load(f"{common.OUT}/slo_{arch}.npz")
o = np.load(f"{common.OUT}/oct_{arch}.npz")
assert (s["y_val"] == o["y_val"]).all() and (s["y_test"] == o["y_test"]).all()
te = common.load_table("testing")
common.save_run(f"avg_{arch}", s["y_val"], (s["p_val"] + o["p_val"]) / 2, s["y_test"],
                (s["p_test"] + o["p_test"]) / 2, te["race"].values)
