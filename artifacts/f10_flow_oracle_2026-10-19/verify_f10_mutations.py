"""Seeded mutations of the F8b oracle and production path; each cheap test must fail.

    PYTHONPATH=src python artifacts/f10_flow_oracle_2026-10-19/verify_f10_mutations.py
"""
import sys
sys.path.insert(0, "tests")
import torch
import crystalatlas.flow_oracle as fo
import test_flow_oracle as T

original_push = fo.TinyFlowOracle.__dict__["_push_current"]
original_tau = fo._tau
original_path = fo.conditional_flow_path

def no_push(): fo.TinyFlowOracle._push_current = staticmethod(lambda c, _: c)
def flip_tau(): fo._tau = lambda x: -original_tau(x)
def drop_action(): fo.conditional_flow_path = lambda *a, torus_action=None, **k: original_path(*a, **k)
def restore():
    fo.TinyFlowOracle._push_current = original_push; fo._tau = original_tau; fo.conditional_flow_path = original_path

tests = {
    "continuity": lambda n: T.test_marginal_and_record_conditional_continuity_equations_hold(n),
    "mc-law+mean": lambda n: T.test_production_paths_sample_the_oracle_law_and_its_conditional_mean(n),

}
for mname, mutate in [("no-push-current", no_push), ("flip-tau", flip_tau), ("path-without-action", drop_action)]:
    for tname, run in tests.items():
        for toy in T.TOYS:
            mutate()
            try:
                run(toy); verdict = "SURVIVED"
            except AssertionError:
                verdict = "killed"
            finally:
                restore()
            print(f"{mname:22s} {tname:14s} {toy:14s} {verdict}", flush=True)
