#!/usr/bin/env python3
"""Submit a study: several arms of one training config, and the evaluation that follows them.

    python scripts/sweep.py <study>.yaml [--dry-run] [--only TAG[,TAG]]

A study file is the whole study, in place of a launcher script (it lives with the study's notes,
not in the repo):

    config: fm                          # configs/pimm/<config>.py
    recipe: preempt                     # configs/launch/<recipe>.yaml (default preempt)
    submit: [--resources.nnodes, "4"]   # pimm submit flags, every arm
    overrides: {epoch: 3}               # training overrides (key: value), every arm
    arms:                               # run name -> its own overrides (and optional submit flags)
      lr1.1e-3: {overrides: {optimizer.lr: 1.1e-3}}
      lr2.2e-3: {overrides: {optimizer.lr: 2.2e-3}, submit: [--chain.jobs, "4"]}
    grid:                               # optional, with or instead of arms: one arm per point of
      optimizer.lr: [1.1e-3, 2.2e-3]    #   the cartesian product, named from its values
      model.block_scales: [0, 3]        #   (lr1.1e-3_block_scales0, ...)
    then:                               # optional: a second training run per arm, after the first
      config: fm_cooldown               #   (here the WSD cooldown of each stable phase)
      suffix: _cool                     #   its run name: <arm><suffix>
      overrides: {model.init: "{run}@last"}
    after_each:                         # optional: one job per arm, once that arm has succeeded
      command: python -m helix.eval heldout $HELIX_EXP/{run} --out $HELIX_EXP/{run}/heldout.json
      time: "02:00:00"
    after_all:                          # optional: one job once every arm has succeeded
      command: python -m helix.eval heldout {runs} --out $HELIX_EXP/<study>.heldout.json

Each arm goes through scripts/submit.sh (so through pimm's launcher, site facts and all) as run
``<arm>`` under $HELIX_EXP. The ``after_*`` commands run in the container (scripts/helix_run.sh) as
one-GPU batch jobs of the site's ``eval`` job kind (helix/sites/<site>.yaml), held by ``--dependency=afterok`` on the arm's
job: submitit requeues a preempted chain under the same job id, so the dependency waits for the
whole chain. ``then`` is submitted the same way, behind its arm, with the study's and the arm's
overrides carried over under its own, EXCEPT the length (``epoch``, ``events``, ``data.*``): a
cooldown's length, architecture and optimizer follow from its ``model.init`` run (FMTrainer), so an
arm's epoch count or data subset must not reach it. In ``then`` overrides ``{run}`` is
the arm's first run; in ``after_*`` commands ``{run}`` is the arm's LAST run (its ``then`` run if
there is one) and ``{runs}`` the run directories of all of them, space-separated. ``$VARS`` in overrides expand from the
site environment (scripts/helix_env.sh).
"""
import argparse
import os
import re
import shlex
import subprocess
import sys

import yaml

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBMIT = os.path.join(H, "scripts", "submit.sh")
#: pimm submit's "job id: <n>" line, its only statement of the id; the pinned pimm's wording is
#: checked by tests/test_pimm_config.py.
JOB_ID = re.compile(r"^\s*job id:\s+(\d+)\s*$", re.M)


def _flags(xs):
    return [str(x) for x in (xs or [])]


def _overrides(*ds):
    out = {}
    for d in ds:
        out.update(d or {})
    return [f"{k}={v}" for k, v in out.items()]


#: Overrides that set a run's length; ``then`` derives its own (see the module docstring).
LENGTH_KEYS = ("epoch", "events")


def grid_arms(grid):
    """The cartesian product of ``{dotted.key: [values]}`` as arms, each named
    ``<last key part><value>`` joined by ``_`` (``optimizer.lr: 1e-3`` -> ``lr0.001``)."""
    import itertools
    keys = list(grid)
    arms = {}
    for vals in itertools.product(*(grid[k] if isinstance(grid[k], list) else [grid[k]] for k in keys)):
        name = "_".join(f"{k.rsplit('.', 1)[-1]}{v}" for k, v in zip(keys, vals))
        arms[name] = {"overrides": dict(zip(keys, vals))}
    return arms


def submit_arm(study, tag, arm, dry, env, after=None):
    cmd = [SUBMIT, study["config"], "--recipe", study.get("recipe", "preempt"), "--run.name", tag,
           *_flags(study.get("submit")), *_flags(arm.get("submit"))]
    if after:
        cmd += ["--resources.dependency", f"afterok:{after}"]
    if dry:
        cmd.append("--dry-run")
    ov = [_expand(x, env) for x in _overrides(study.get("overrides"), arm.get("overrides"))]
    if ov:
        cmd += ["--", *ov]
    print("+", shlex.join(cmd), flush=True)
    out = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE).stdout
    sys.stdout.write(out)
    m = JOB_ID.search(out)
    if not m and not dry:
        raise SystemExit(f"sweep: no job id in pimm submit's output for {tag}")
    return m.group(1) if m else None


def _expand(s, env):
    """``$VAR`` / ``${VAR}`` from the site environment; anything else is left as written."""
    return re.sub(r"\$\{?(\w+)\}?", lambda m: env.get(m.group(1), m.group(0)), s)


def site_env():
    """helix_env.sh's exports, for the after-jobs' sbatch flags."""
    out = subprocess.run(["bash", "-c", f"source {shlex.quote(os.path.join(H, 'scripts', 'helix_env.sh'))} && env -0"],
                         check=True, stdout=subprocess.PIPE).stdout
    return dict(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)


def submit_after(spec, deps, name, fmt, env, dry):
    command = _expand(spec["command"], env)
    for k, v in fmt.items():                       # not str.format: commands may hold their own braces
        command = command.replace("{" + k + "}", v)
    sb = ["sbatch", "--parsable", "--nodes=1", f"--time={spec.get('time', '02:00:00')}", f"--job-name={name}",
          f"--output={env.get('HELIX_EXP', '.')}/{name}-%j.out"]
    # the site's `eval` job kind: one A100 with its cores and memory, on a QOS that does not
    # preempt (a preempted evaluation starts over)
    for flag, key in (("account", "ACCOUNT"), ("qos", "QOS"), ("constraint", "CONSTRAINT"),
                      ("partition", "PARTITION"), ("gpus", "GPUS"), ("cpus-per-task", "CPUS_PER_TASK"),
                      ("mem", "MEM")):
        v = env.get(f"HELIX_SLURM_EVAL_{key}")
        if v:
            sb.append(f"--{flag}={v}")
    if not env.get("HELIX_SLURM_EVAL_GPUS"):
        raise SystemExit("sweep: this site declares no scheduler.eval (helix/sites/<site>.yaml); "
                         "evaluation jobs need a GPU")
    if deps:
        # cancelled, not pending forever, when an arm fails (no kill_invalid_depend in slurm.conf)
        sb += ["--dependency=afterok:" + ":".join(deps), "--kill-on-invalid-dep=yes"]
    wrap = (f"cd {shlex.quote(H)} && HELIX_INTERACTIVE=0 HDF5_USE_FILE_LOCKING=FALSE "
            f"scripts/helix_run.sh {command}")
    sb.append(f"--wrap={wrap}")
    print("+", shlex.join(sb), flush=True)
    if not dry:
        jid = subprocess.run(sb, check=True, text=True, stdout=subprocess.PIPE).stdout.strip()
        print(f"  {name}: job {jid}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("study")
    ap.add_argument("--dry-run", action="store_true", help="render every submission, submit nothing")
    ap.add_argument("--only", default=None, help="comma-separated arm names")
    a = ap.parse_args()
    study = yaml.safe_load(open(a.study))
    arms = dict(study.get("arms") or {})
    for name, arm in grid_arms(study.get("grid") or {}).items():
        if name in arms:
            raise SystemExit(f"sweep: grid arm {name} is also in arms")
        arms[name] = arm
    if not arms:
        raise SystemExit("sweep: the study has no arms and no grid")
    if a.only:
        keep = a.only.split(",")
        unknown = sorted(set(keep) - set(arms))
        if unknown:
            raise SystemExit(f"sweep: no arm(s) {unknown}; the study has {sorted(arms)}")
        arms = {k: arms[k] for k in keep}
    env = site_env()
    jobs = {}
    # Each arm is complete (its run, its `then`, its after_each) before the next is submitted: a
    # failing submission stops the study, and the arms already submitted keep their evaluation.
    for tag, arm in arms.items():
        jid = submit_arm(study, tag, arm or {}, a.dry_run, env)
        then = study.get("then")
        if then:
            # the stage continues the arm: the study's and the arm's overrides (its seed, its
            # masking) but not its length, then the stage's own on top
            ov = {k: v for d in (study.get("overrides"), (arm or {}).get("overrides")) for k, v in (d or {}).items()
                  if k not in LENGTH_KEYS and not k.startswith("data.")}
            ov.update({k: str(v).replace("{run}", tag) for k, v in (then.get("overrides") or {}).items()})
            stage = dict(config=then["config"], recipe=then.get("recipe", study.get("recipe", "preempt")),
                         submit=then.get("submit"), overrides=ov)
            tag = tag + then.get("suffix", "_then")
            jid = submit_arm(stage, tag, {}, a.dry_run, env, after=jid)
        jobs[tag] = jid
        if study.get("after_each"):
            submit_after(study["after_each"], [jid] if jid else [], f"{tag}-after", dict(run=tag), env, a.dry_run)
    if study.get("after_all"):
        deps = [j for j in jobs.values() if j]
        submit_after(study["after_all"], deps, f"{os.path.splitext(os.path.basename(a.study))[0]}-after",
                     dict(runs=" ".join(os.path.join(env.get("HELIX_EXP", "."), t) for t in jobs)), env, a.dry_run)


if __name__ == "__main__":
    main()
