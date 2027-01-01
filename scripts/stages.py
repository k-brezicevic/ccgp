"""The build steps after the UVs (proportions -> refs), with checkpoints, partial reruns and a quick preview. Run with Blender's
Python through scripts/stages.sh (Git Bash, from anywhere):

  scripts/stages.sh                    every step, proportions -> refs (what run_all.sh runs after the UVs)
  scripts/stages.sh --changed eyes     after editing a step: that step and the steps it affects (cheap steps always,
                                       the slow ones (wrinkles, textures, hair_groom, export_grooms) only if they
                                       depend on it: AFFECTS); a step that cannot run again on a finished mesh
                                       (rig, skull, nose, lips, jaw) restarts from its checkpoint, as --from
  scripts/stages.sh --from eyes        restore the checkpoint taken before the step, run it and every step after it
  scripts/stages.sh --only textures materials      just these steps, in pipeline order
  scripts/stages.sh --preview eyes     run the head step (and the head steps it affects) on copies in work/preview,
                                       then render before / after sheets against the front close-up (render_preview.py)
                                       into work/preview: a minute or two instead of the whole build; outputs untouched.
                                       The preview files (work/preview/out/<sex>_base.blend) get that sex's reference
                                       photos (build_refs.py): open one, Front / Right view, to compare with the photos.
                                       --preview jaw: the jaw and the head steps after it (~1 min)
  scripts/stages.sh --preview          the sheets for the current outputs only
  scripts/stages.sh --list             the steps, what each affects, their last run time, the checkpoints
  scripts/stages.sh --undo             put the outputs back as they were before the last run (.blend, .fbx, joint
                                       offsets; textures are in git, grooms are rebuilt by hair_groom / export_grooms)
Options: --with STEP... (add steps --changed would skip), --to STEP (stop after it), --sex male|female (preview; and
the textures step: that sex's maps only, about half the time), --tex eye (the textures step: the eyeball maps only, in
seconds: after a change of the iris / pupil sizes), --regions eyes,eye_r,... (preview crops: eyes, eye_r, eye_l, nose,
mouth, face), -n (print the plan only).

Checkpoints (work/checkpoints/before_<step>/): the outputs as they were just before each step ran (about 30 MB each).
A run deletes the checkpoints of the steps after its first one and writes them again as it goes, so a skipped step
has none until a run includes it. Each step's log is kept in work/checkpoints/logs/, its run time in times.tsv.
A failing step stops the run (blender --python-exit-code).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
WORK = os.path.join(ROOT, "work")
CKPT = os.path.join(WORK, "checkpoints")
PREVIEW = os.path.join(WORK, "preview")
BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe")
FILES = [f"{b}.{e}" for b in ("male_base", "female_base", "base_shared") for e in ("blend", "fbx")] + \
        ["ccgp_joint_offsets.json"]
UE_SKELETON = os.path.join(ROOT, "ue5", "SKM_Manny_Simple.FBX")

# name, script, timeout (s), the log lines worth showing, title; the order is the pipeline's
STAGES = [
    ("proportions", "build_proportions.py", 600, r"proportions female|saved|ERROR",
     "female shoulders raised (before the rig)"),
    ("rig", "build_rig.py", 900, r"^(male|female):|heat weights|weights:|Body_Sex|saved|ERROR",
     "UE5 Mannequin skeleton + weights"),
    ("skull", "build_skull.py", 600, r"skull", "head sides in from the ear's middle to its top"),
    ("nose", "build_nose.py", 600, r"tip vertex|verts,", "finer nose tip, centre line fitted to the side close-up"),
    ("lips", "build_lips.py", 600, r"lips:|interior|verts,", "finer lips and chin crease, profile fitted"),
    ("jaw", "build_jaw.py", 600, r"target edge|moved|verts,", "jaw edge carved to the drawn jaw lines"),
    ("eyes", "build_eyes.py", 600, r"eye surface|eye [rl]:|lower lids:|verts,", "lid openings, inner lid rims, eyeballs"),
    ("brows", "build_brows.py", 600, r"brows:|verts,", "eyebrow cards"),
    ("lashes", "build_lashes.py", 600, r"eye [rl]:|verts,", "eyelash cards"),
    ("hair", "build_hair.py", 600, r"thickness|shell|verts,", "scalp hair shell"),
    ("ears", "build_ears.py", 600, r"ear verts", "ear relief"),
    ("mouth", "build_mouth.py", 900, r"mouth:|verts,", "the lips cut open, mouth bag, teeth, tongue"),
    ("expressions", "build_expressions.py", 900, r"^(male|female):|morph targets", "expression morph targets"),
    ("crotch", "build_crotch.py", 600, r"crotch:|saved", "female crotch"),
    ("params", "build_params.py", 1800, r"Body_|untangle|saved", "body parameters (base_shared)"),
    ("wrinkles", "build_wrinkles.py", 900, r"landmarks|^map |saved", "expression wrinkle maps"),
    ("textures", "build_textures.py", 1800, r"seen by a photo|gains", "skin, eye, brow, lash, hair, mouth textures"),
    ("materials", "build_materials.py", 600, r"^materials:", "materials"),
    ("hair_groom", "build_hair_groom.py", 2400, r"guides|groom of", "long hair groom"),
    ("export_grooms", "export_grooms.py", 1200, r"\.abc", "hair grooms for UE5 (Alembic)"),
    ("refs", "build_refs.py", 600, r"Ref_|saved", "reference photos in base_shared.blend"),
]
NAMES = [s[0] for s in STAGES]
NEEDS_UE = NAMES[:NAMES.index("wrinkles") + 1]     # skipped without ue5/SKM_Manny_Simple.FBX (as run_all.sh)
BLEND_ARG = {"refs": "base_shared.blend"}           # opened by blender before the script
# steps that rebuild their own part on a finished mesh (strip / undo their last run first); rig, skull, nose, lips and
# jaw do not
# (build_mouth.py: MOUTH_REMOVE before re-running an earlier head step), so those restart from their checkpoint
RERUN_SAFE = set(NAMES[NAMES.index("eyes"):])
# the slow steps
SLOW = ["wrinkles", "textures", "hair_groom", "export_grooms"]
# --changed X runs X, every cheap step after it, and the slow steps after it listed here (default: all of them).
# Hand-checked: what each slow step reads, and whether X (through the cheap steps it sets off) changes that.
#   wrinkles      the male head (UVs, the expression morph targets, positions around the eyes / mouth / brows)
#   textures      the skin surface the photos are projected on (positions and UVs of Head / Body), the mouth
#   hair_groom    the hair shell, the skin as its collider, the body's shape keys and weights (copied at build time)
#   export_grooms the groom
# eyes: the lid skin moves by a fraction of a millimetre: the textures change by less than 1e-6 on average (checked
# on the lower-lid rim change); add --with textures for a larger change of the lid skin.
AFFECTS = {
    "eyes": [],
    "brows": [], "lashes": [],
    "hair": ["textures", "hair_groom", "export_grooms"],
    "ears": ["wrinkles", "textures", "hair_groom", "export_grooms"],
    "mouth": ["wrinkles", "textures"],
    "expressions": ["wrinkles", "hair_groom", "export_grooms"],
    "crotch": ["textures"],
    "params": ["hair_groom", "export_grooms"],
    "wrinkles": ["wrinkles"],
    "textures": ["textures"],
    "materials": [],
    "hair_groom": ["hair_groom", "export_grooms"],
    "export_grooms": ["export_grooms"],
    "refs": [],
}
# what --preview runs
HEAD_STEPS = ["skull", "nose", "lips", "jaw", "eyes", "brows", "lashes", "hair", "ears", "mouth"]
# --preview X of a step that runs on the finished mesh: X and the steps whose parts X strips (build_eyes.strip)
PREVIEW_FOLLOW = {"eyes": ["brows", "lashes", "hair"]}
PREVIEW_REGIONS = {"skull": "face", "nose": "nose,face", "lips": "mouth,nose", "eyes": "eye_r,eye_l,eyes",
                   "brows": "eyes,face",
                   "jaw": "face", "lashes": "eye_r,eye_l", "hair": "face", "ears": "face", "mouth": "mouth"}


def plan_changed(x, extra):
    i = NAMES.index(x)
    if x not in RERUN_SAFE:
        return NAMES[i:], True
    slow = AFFECTS.get(x, SLOW)
    run = [n for n in NAMES[i:] if n == x or n not in SLOW or n in slow or n in extra]
    return run, False


def fmt(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def times():
    p = os.path.join(CKPT, "times.tsv")
    out = {}
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            k, v, *_ = line.rstrip("\n").split("\t")
            out[k] = float(v)
    return out


def ckpt_dir(name):
    return os.path.join(CKPT, f"before_{name}")


def save_ckpt(name):
    d = ckpt_dir(name)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    for f in FILES:
        if os.path.exists(os.path.join(OUT, f)):
            shutil.copy2(os.path.join(OUT, f), d)


def restore(d, dest=OUT):
    for f in FILES:
        if os.path.exists(os.path.join(d, f)):
            shutil.copy2(os.path.join(d, f), dest)


def run_stage(name, env=None, quiet=False, args=()):
    """blender on the step's script (args: after --); True if it succeeded"""
    _, script, timeout, show, title = STAGES[NAMES.index(name)]
    cmd = [BLENDER, "-b"]
    if name in BLEND_ARG:
        cmd.append(os.path.join((env or {}).get("CCGP_OUTPUT", OUT), BLEND_ARG[name]))
    cmd += ["--factory-startup", "--python-exit-code", "1", "-P", os.path.join(ROOT, "scripts", script)]
    if args:
        cmd += ["--"] + list(args)
    print(f"== {name}: {title}" + (f" ({' '.join(args)})" if args else ""), flush=True)
    logd = os.path.join(PREVIEW if env else CKPT, "logs")
    os.makedirs(logd, exist_ok=True)
    pat = re.compile(show + r"|Error|Traceback")
    t0 = time.time()
    ok = True
    with open(os.path.join(logd, f"{name}.log"), "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", env={**os.environ, **(env or {})})
        try:
            for line in p.stdout:
                log.write(line)
                if pat.search(line) and not quiet:
                    print("   " + line.rstrip(), flush=True)
                if time.time() - t0 > timeout:
                    raise subprocess.TimeoutExpired(cmd, timeout)
            p.wait()
            ok = p.returncode == 0
        except subprocess.TimeoutExpired:
            p.kill()
            print(f"   timed out after {timeout} s", flush=True)
            ok = False
    dt = time.time() - t0
    print(f"   {name}: {'done' if ok else 'FAILED'} in {fmt(dt)}", flush=True)
    if ok and env is None and not args:      # (a partial run's time is no estimate for the step)
        with open(os.path.join(CKPT, "times.tsv"), "a", encoding="utf-8") as f:
            f.write(f"{name}\t{dt:.1f}\t{time.strftime('%Y-%m-%d %H:%M')}\n")
    return ok


def build(run, restore_from=None, dry=False, show_skip=True, step_args=None):
    if not os.path.exists(UE_SKELETON):
        skipped = [n for n in run if n in NEEDS_UE]
        if skipped:
            print("== rig and head steps skipped: ue5/SKM_Manny_Simple.FBX not found: " + " ".join(skipped))
        run = [n for n in run if n not in NEEDS_UE]
    skipped = [n for n in NAMES[NAMES.index(run[0]):] if n not in run] if run and show_skip else []
    T = times()
    est = sum(T.get(n, 0) for n in run)
    print("run:  " + " ".join(run) + (f"   (about {fmt(est)} by the last run times)" if est else ""))
    if skipped:
        print("skip: " + " ".join(skipped))
    if restore_from:
        print(f"from the checkpoint before {restore_from}")
    if dry or not run:
        return True
    if restore_from:
        d = ckpt_dir(restore_from)
        if not os.path.isdir(d):
            if restore_from not in RERUN_SAFE:
                sys.exit(f"no checkpoint before {restore_from} (work/checkpoints): run the full build "
                         f"(scripts/run_all.sh, or scripts/stages.sh) once")
            print(f"no checkpoint before {restore_from}: running on the current outputs ({restore_from} and the "
                  f"steps after it rebuild their parts)")
        else:
            restore(d)
    first = NAMES.index(run[0])
    for n in NAMES[first + 1:]:              # out of date once run[0] runs
        if os.path.isdir(ckpt_dir(n)):
            shutil.rmtree(ckpt_dir(n))
    json.dump({"first": run[0], "time": time.strftime("%Y-%m-%d %H:%M")},
              open(os.path.join(CKPT, "last_run.json"), "w"))
    t0 = time.time()
    for n in run:
        save_ckpt(n)
        if not run_stage(n, args=(step_args or {}).get(n, ())):
            print(f"stopped at {n} (log: work/checkpoints/logs/{n}.log); scripts/stages.sh --undo puts the outputs "
                  f"back as before this run")
            return False
    print(f"done in {fmt(time.time() - t0)}")
    if "textures" in run or "wrinkles" in run:
        print("Blender: reload the images (Image > Reload); UE: reimport the textures")
    if any(n in run for n in NAMES[:NAMES.index("params") + 1]):
        print("UE: reimport the FBX files (and rebind the grooms if the vertex count changed)")
    if "export_grooms" in run:
        print("UE: reimport the grooms (output/grooms)")
    return True


def preview(steps, sexes, regions, extra):
    """head steps on copies in work/preview/out, then the before / after sheets"""
    out = os.path.join(PREVIEW, "out")
    run = []
    if steps:
        bad = [s for s in steps if s not in HEAD_STEPS]
        if bad:
            sys.exit(f"--preview runs head steps only ({' '.join(HEAD_STEPS)}), not {' '.join(bad)}")
        x = min(steps, key=NAMES.index)
        if x in RERUN_SAFE:     # on the finished mesh: only what the step strips comes back
            want = set(steps) | set(extra) | {f for s in steps for f in PREVIEW_FOLLOW.get(s, [])}
            run = [n for n in HEAD_STEPS if n in want]
        else:                   # from the checkpoint before it: every head step after it
            run = HEAD_STEPS[HEAD_STEPS.index(x):]
        src = OUT
        if x not in RERUN_SAFE:
            src = ckpt_dir(x)
            if not os.path.isdir(src):
                sys.exit(f"no checkpoint before {x}: run the full build once")
        if os.path.isdir(out):
            shutil.rmtree(out)
        os.makedirs(out)
        restore(src, out)
        shutil.copytree(os.path.join(OUT, "textures"), os.path.join(out, "textures"))   # the materials' //textures
        print("preview run: " + " ".join(run))
        t0 = time.time()
        for n in run:
            if not run_stage(n, env={"CCGP_OUTPUT": out}):
                sys.exit(f"stopped at {n} (log: work/preview/logs/{n}.log)")
        for sex in sexes:       # that sex's reference photos in its preview file
            r = subprocess.run([BLENDER, "-b", os.path.join(out, f"{sex}_base.blend"), "--factory-startup",
                                "--python-exit-code", "1", "-P", os.path.join(ROOT, "scripts", "build_refs.py"), "--",
                                sex], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode:
                print(r.stdout[-3000:])
                sys.exit(f"reference photos failed for {sex}")
        print(f"   head steps in {fmt(time.time() - t0)}")
        print("   files: " + ", ".join(os.path.join(out, f"{s}_base.blend") for s in sexes)
              + " (with the reference photos: Front / Right view)")
    regs = regions or ",".join(dict.fromkeys(",".join(PREVIEW_REGIONS[s] for s in steps).split(","))) if steps \
        else (regions or "eyes,nose,mouth")
    sheets = []
    for sex in sexes:
        blends = [os.path.join(out, f"{sex}_base.blend"), os.path.join(OUT, f"{sex}_base.blend")] if run else \
            [os.path.join(OUT, f"{sex}_base.blend")]
        cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P",
               os.path.join(ROOT, "scripts", "render_preview.py"), "--", sex, PREVIEW, regs] + blends
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        sheets += [l.split("preview: ", 1)[1] for l in r.stdout.splitlines() if l.startswith("preview: ")]
        if r.returncode:
            print(r.stdout[-3000:])
            sys.exit(f"preview render failed for {sex}")
    print("sheets (photo | photo + outline of the visible eyeball and mouth opening, red: "
          + ("after, blue: before" if run else "the model") + " / "
          + ("before | after" if run else "model and photo 50 % | model") + "):")
    for s in sheets:
        print("   " + s)


def main():
    a = sys.argv[1:]
    opts = {"--changed": [], "--from": [], "--only": [], "--with": [], "--to": [], "--sex": [], "--regions": [],
            "--tex": [], "--preview": None}
    flags = set()
    cur = None
    for x in a:
        if x in ("--list", "--undo", "-n"):
            flags.add(x)
            cur = None
        elif x in opts:
            cur = x
            if opts[x] is None:
                opts[x] = []
        elif cur:
            opts[cur].append(x)
        else:
            sys.exit(f"unexpected argument {x}: see the top of scripts/stages.py")
    for k in ("--changed", "--from", "--only", "--with", "--to") + (("--preview",) if opts["--preview"] else ()):
        bad = [n for n in opts[k] if n not in NAMES]
        if bad:
            sys.exit(f"unknown step(s) {bad}; steps: {' '.join(NAMES)}")
    os.makedirs(CKPT, exist_ok=True)
    if "--list" in flags:
        T = times()
        print(f"{'step':14} {'last run':>8}  checkpoint  rerun  --changed also runs the slow steps")
        for n in NAMES:
            slow = [s for s in plan_changed(n, [])[0] if s in SLOW and s != n]
            print(f"{n:14} {fmt(T[n]) if n in T else '-':>8}  {'yes' if os.path.isdir(ckpt_dir(n)) else '-':10}"
                  f"  {'yes' if n in RERUN_SAFE else 'from checkpoint':5}  {' '.join(slow) or '-'}")
        return
    if "--undo" in flags:
        p = os.path.join(CKPT, "last_run.json")
        if not os.path.exists(p):
            sys.exit("no run to undo")
        last = json.load(open(p))
        d = ckpt_dir(last["first"])
        if not os.path.isdir(d):
            sys.exit(f"the checkpoint before {last['first']} is gone")
        restore(d)
        print(f"outputs restored to before the run of {last['time']} (from {last['first']}); textures: git checkout, "
              f"grooms: rerun hair_groom / export_grooms if that run rebuilt them")
        return
    if opts["--preview"] is not None:
        preview(opts["--preview"], opts["--sex"] or ["male", "female"], ",".join(opts["--regions"]), opts["--with"])
        return
    dry = "-n" in flags
    restore_from = None
    if opts["--changed"]:
        x = min(opts["--changed"], key=NAMES.index)
        run, from_ckpt = plan_changed(x, opts["--with"])
        for y in opts["--changed"][1:]:
            run = sorted(set(run) | set(plan_changed(y, opts["--with"])[0]), key=NAMES.index)
        restore_from = x if from_ckpt else None
    elif opts["--from"]:
        x = opts["--from"][0]
        run, restore_from = NAMES[NAMES.index(x):], x
    elif opts["--only"]:
        run = sorted(set(opts["--only"]), key=NAMES.index)
    else:
        run = list(NAMES)
    if opts["--to"]:
        run = [n for n in run if NAMES.index(n) <= NAMES.index(opts["--to"][0])]
    bad = [x for x in opts["--sex"] if x not in ("male", "female")] + [x for x in opts["--tex"] if x != "eye"]
    if bad:
        sys.exit(f"unknown --sex / --tex value(s) {bad}")
    tex = opts["--sex"] + opts["--tex"]       # the textures step: these sexes / the eyeball maps only
    ok = build(run, restore_from, dry, show_skip=not opts["--only"], step_args={"textures": tex} if tex else None)
    sys.exit(0 if ok else 1)


main()
