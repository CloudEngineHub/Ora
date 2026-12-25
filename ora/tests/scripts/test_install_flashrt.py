"""CPU tests for envs/flashrt/install.sh: the checkouts and the kernel library, against local repositories.

No network, no GPU, no compiler: FlashRT and FlashRT-Nexus are small git repositories made here, ``nvcc`` is a
stand-in that says its release, and the FlashRT stand-in's build script compiles and links as the real ones do
(every unit in the background, objects kept between builds, the link taking whatever objects exist).
"""

import importlib.util
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location("serve_flashrt", ROOT / "serving/flashrt/serve.py")
serve = importlib.util.module_from_spec(_SPEC)  # the launcher: what its check says of an install
_SPEC.loader.exec_module(serve)
BUILD = """#!/bin/bash
# as FlashRT's csrc/hybrid_*/build.sh: units compiled in the background, an object kept when its unit fails
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../../flash_rt/libflashrt_hybrid_sm90.so}
objdir=$OBJDIR
mkdir -p "$objdir"
objs=()
for s in "$here"/*.unit; do
  o=$objdir/$(basename "$s" .unit).o
  objs+=("$o")
  { if grep -q broken "$s"; then echo "error: $s" >&2; else cp "$s" "$o"; fi; } &
done
wait
cat "${objs[@]}" > "$out"
echo "built $out"
"""


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo, files, message):
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def node(tmp_path):
    """A checkout with install.sh, two upstream repositories and the commits of FlashRT to pin."""
    remotes = {}
    for name in ("FlashRT", "FlashRT-Nexus"):
        remotes[name] = tmp_path / "remote" / name
        remotes[name].mkdir(parents=True)
        _git(remotes[name], "init", "-q", "-b", "main")
        _git(remotes[name], "config", "uploadpack.allowAnySHA1InWant", "true")  # as a hosting service serves a commit
    unit = "csrc/hybrid_sm90/"
    first = _commit(
        remotes["FlashRT"],
        {"flash_rt/__init__.py": "", unit + "build.sh": BUILD, unit + "a.unit": "a1 ", unit + "b.unit": "b1 "},
        "first",
    )
    broken = _commit(remotes["FlashRT"], {unit + "a.unit": "a2 ", unit + "b.unit": "broken "}, "b does not compile")
    fixed = _commit(remotes["FlashRT"], {unit + "b.unit": "b3 "}, "fixed")
    _git(remotes["FlashRT"], "checkout", "-q", "-b", "next")  # beside main: a commit with one more file
    added = _commit(remotes["FlashRT"], {unit + "c.unit": "c1 "}, "one more unit")
    _git(remotes["FlashRT"], "checkout", "-q", "main")
    nexus = _commit(
        remotes["FlashRT-Nexus"],
        {"flashrt_nexus/__init__.py": "", "examples/ora_robot/targets.py": 'print("sm90 fp8 mixed")\n'},
        "nexus",
    )
    checkout = tmp_path / "ora"
    (checkout / "envs/flashrt").mkdir(parents=True)
    shutil.copy(ROOT / "envs/flashrt/install.sh", checkout / "envs/flashrt/install.sh")
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in (
        ("nvcc", 'echo "Cuda compilation tools, release ${TOOLKIT:-13.0}, V${TOOLKIT:-13.0}.88"'),
        ("python", "exit 0"),  # the engine's import check at the end
    ):
        (tools / name).write_text("#!/bin/bash\n" + body + "\n")
        (tools / name).chmod(0o755)

    def pin(flashrt):
        (checkout / "envs/flashrt/sources.env").write_text(
            f"FLASHRT_URL={remotes['FlashRT']}\nFLASHRT_REV={flashrt}\n"
            f"FLASHRT_NEXUS_URL={remotes['FlashRT-Nexus']}\nFLASHRT_NEXUS_REV={nexus}\n"
        )

    environment = {"PATH": f"{tools}:{os.defpath}", "HOME": str(tmp_path), "FLASHRT_PYTHON": str(tools / "python"),
                   "FLASHRT_LIBRARIES": "sm90"}  # fmt: skip

    def install(*args, **env):
        return subprocess.run(
            ["bash", "envs/flashrt/install.sh", *args],
            cwd=checkout,
            capture_output=True,
            text=True,
            timeout=60,
            env={**environment, **env},
        )

    fields = dict(pin=staticmethod(pin), install=staticmethod(install), remotes=remotes, nexus=nexus)
    fields["environment"] = environment
    commits = dict(first=first, broken=broken, fixed=fixed, added=added)
    return type("Node", (), dict(fields, sources=checkout / ".cache/flashrt", **commits))


def test_a_library_is_never_linked_from_another_commits_objects(node, monkeypatch):
    """A node through a pin move whose build fails, and what the launcher's check says at each point: installed,
    the pin moved, the build failed, installed again."""
    monkeypatch.setattr(serve, "ROOT", node.sources.parents[1])  # the launcher of this checkout (its sources.env)
    library = node.sources / "FlashRT/flash_rt/libflashrt_hybrid_sm90.so"
    stamp = node.sources / "build/sm90/.built"
    node.pin(node.first)
    result = node.install()
    assert result.returncode == 0, result.stderr
    assert (library.read_text(), stamp.read_text().split()) == ("a1 b1 ", [node.first, "13"])
    assert _git(node.sources / "FlashRT", "rev-parse", "HEAD") == node.first
    assert serve.stale_sources(node.sources, "sm90") is None
    assert "sm90: built" in node.install().stdout  # again: kept
    # The pin moves to a commit where one unit does not compile. Its object of the previous commit is still in the
    # build directory, and the build script would link it: the library has to fail, not be recorded as this commit.
    node.pin(node.broken)
    assert "FlashRT in" in serve.stale_sources(node.sources, "sm90")  # before the setup has run again
    result = node.install()
    assert result.returncode != 0 and "building libflashrt_hybrid_sm90.so failed" in result.stderr
    assert not stamp.exists() and not library.with_name(library.name + ".building").exists()
    assert library.read_text() == "a1 b1 "  # the previous commit's library, whole, and not taken for this one:
    assert "libflashrt_hybrid_sm90.so has no record of a finished build" in serve.stale_sources(node.sources, "sm90")
    assert node.install().returncode != 0  # and it is tried again, not taken as built
    node.pin(node.fixed)
    result = node.install()
    assert result.returncode == 0, result.stderr
    assert (library.read_text(), stamp.read_text().split()) == ("a2 b3 ", [node.fixed, "13"])
    assert serve.stale_sources(node.sources, "sm90") is None


def test_a_setup_that_stops_before_the_library_is_in_place_leaves_no_record(node, tmp_path, monkeypatch):
    """The record of a build is written after the library has taken its place. A setup that stops between the build
    and that leaves the previous library without a record: the launcher asks for the setup again."""
    monkeypatch.setattr(serve, "ROOT", node.sources.parents[1])
    library = node.sources / "FlashRT/flash_rt/libflashrt_hybrid_sm90.so"
    stamp = node.sources / "build/sm90/.built"
    node.pin(node.first)
    assert node.install().returncode == 0
    node.pin(node.fixed)
    stopped = tmp_path / "bin/mv"  # the finished library cannot be put in place
    stopped.write_text(f'#!/bin/bash\n[[ "$*" != *.so.building* ]] || exit 1\nexec {shutil.which("mv")} "$@"\n')
    stopped.chmod(0o755)
    assert node.install().returncode != 0
    assert library.read_text() == "a1 b1 " and not stamp.exists()
    assert "has no record of a finished build" in serve.stale_sources(node.sources, "sm90")
    stopped.unlink()
    result = node.install()
    assert result.returncode == 0, result.stderr
    assert (library.read_text(), stamp.read_text().split()) == ("a2 b3 ", [node.fixed, "13"])
    assert serve.stale_sources(node.sources, "sm90") is None


def test_the_toolkit_is_asked_first(node):
    node.pin(node.first)
    result = node.install("--toolkit")
    assert result.returncode == 0 and "(CUDA 13)" in result.stdout
    assert not node.sources.exists()
    for arguments in (["--toolkit"], []):
        result = node.install(*arguments, TOOLKIT="12.3")
        assert result.returncode != 0 and "is CUDA 12; the library links the CUDA 13 runtime" in result.stderr
        assert not node.sources.exists()  # nothing was checked out for a build that cannot happen


def test_a_developers_checkout_is_left_where_it_is(node):
    node.pin(node.first)
    assert node.install().returncode == 0
    work = node.sources / "FlashRT"
    shutil.rmtree(work)
    subprocess.run(["git", "clone", "-q", str(node.remotes["FlashRT"]), str(work)], check=True)  # full, on main
    commits = _git(work, "rev-list", "--count", "HEAD")
    result = node.install()
    assert result.returncode == 0, result.stderr
    assert "FlashRT: on branch main, a developer's checkout: left as it is" in result.stdout
    assert _git(work, "symbolic-ref", "--short", "HEAD") == "main" and _git(work, "rev-parse", "HEAD") == node.fixed
    assert _git(work, "rev-list", "--count", "HEAD") == commits  # not made shallow
    # the library is built from what that checkout holds, and stamped so
    assert (work / "flash_rt/libflashrt_hybrid_sm90.so").read_text() == "a2 b3 "
    assert (node.sources / "build/sm90/.built").read_text().split() == [node.fixed, "13"]


def test_what_is_in_the_setups_checkout_is_not_overwritten(node):
    """The setup moves its own (detached) checkout to a new pin. What someone changed there in the meantime stays:
    the setup stops and says what is in the way."""
    node.pin(node.first)
    assert node.install().returncode == 0
    work = node.sources / "FlashRT"
    edited = work / "flash_rt/__init__.py"
    edited.write_text("# a local fix\n")  # a tracked file, edited in the checkout
    node.pin(node.fixed)
    result = node.install()
    assert result.returncode != 0 and "has local changes" in result.stderr
    assert edited.read_text() == "# a local fix\n" and _git(work, "rev-parse", "HEAD") == node.first
    _git(work, "add", "-A")  # staged: the same
    assert node.install().returncode != 0 and edited.read_text() == "# a local fix\n"
    _git(work, "reset", "-q", "--hard")
    new = work / "csrc/hybrid_sm90/c.unit"  # an untracked file is not in the way of this commit: kept, checkout moved
    new.write_text("mine")
    result = node.install()
    assert result.returncode == 0, result.stderr
    assert new.read_text() == "mine" and _git(work, "rev-parse", "HEAD") == node.fixed
    node.pin(node.added)  # ... and it is in the way of this one, which has a file of that name: kept, not moved
    result = node.install()
    assert result.returncode != 0 and "was not moved to" in result.stderr
    assert new.read_text() == "mine" and _git(work, "rev-parse", "HEAD") == node.fixed


def test_one_setup_at_a_time(node):
    import fcntl

    node.pin(node.first)
    node.sources.mkdir(parents=True)
    with open(node.sources / ".install.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # another setup is in these sources
        running = subprocess.Popen(
            ["bash", "envs/flashrt/install.sh"], cwd=node.sources.parents[1], env=node.environment,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )  # fmt: skip
        try:
            running.wait(timeout=1.5)
            waited = False
        except subprocess.TimeoutExpired:
            waited = True
        assert waited and not (node.sources / "FlashRT").exists()  # it has not touched the sources
        fcntl.flock(held, fcntl.LOCK_UN)
    out, err = running.communicate(timeout=60)
    assert running.returncode == 0, err
    assert "another setup is working" in out and _git(node.sources / "FlashRT", "rev-parse", "HEAD") == node.first


def test_a_git_lock_is_left_where_it_is(node):
    node.pin(node.first)
    assert node.install().returncode == 0
    lock = node.sources / "FlashRT/.git/index.lock"
    lock.write_text("")  # another git command is running there, or one stopped
    node.pin(node.fixed)
    result = node.install()
    assert result.returncode != 0 and "index.lock" in result.stderr
    assert lock.exists() and _git(node.sources / "FlashRT", "rev-parse", "HEAD") == node.first
    lock.unlink()
    assert node.install().returncode == 0


def test_a_checkout_is_made_beside_its_place(node):
    """A new checkout is made in a scratch directory of this run's own and moved into place when it is whole, so a
    run that stops leaves no half-made checkout. No other directory of the sources is the setup's to remove, whatever
    its name: FLASHRT_SOURCES can be a directory the user keeps other things in."""
    node.pin(node.first)
    beside = node.sources / "FlashRT.incoming"
    (beside / ".git").mkdir(parents=True)
    (beside / "half").write_text("somebody's")
    result = node.install()
    assert result.returncode == 0, result.stderr
    assert (beside / "half").read_text() == "somebody's"
    assert _git(node.sources / "FlashRT", "rev-parse", "HEAD") == node.first
    assert not (node.sources / "FlashRT/half").exists()
    assert sorted(path.name for path in node.sources.glob("FlashRT*")) == [
        "FlashRT",
        "FlashRT-Nexus",
        "FlashRT.incoming",
    ]
    plain = node.sources / "plain"  # the checkout has the mode of any directory made here, not the scratch's
    plain.mkdir()
    assert (node.sources / "FlashRT").stat().st_mode == plain.stat().st_mode
    # a directory in the checkout's place that is not one (no commit): not the setup's to remove
    work = node.sources / "FlashRT-Nexus"
    shutil.rmtree(work)
    work.mkdir()
    _git(work, "init", "-q")
    (work / "notes").write_text("keep")
    result = node.install()
    assert result.returncode != 0 and "is not a checkout the setup can move" in result.stderr
    assert (work / "notes").read_text() == "keep"


def test_a_fetch_that_fails_leaves_nothing_behind(node):
    node.pin("0" * 40)
    result = node.install()
    assert result.returncode != 0 and "cannot fetch FlashRT" in result.stderr
    assert not list(node.sources.glob("FlashRT*"))  # no checkout, and no scratch directory of this run


@pytest.mark.parametrize("tool", ["mktemp", "git", "mv"])
def test_a_step_of_a_new_checkout_that_fails_ends_it_there(node, tmp_path, tool):
    """Making the scratch directory, checking the commit out, moving it into place: when one fails, nothing after
    it runs. The checkout is not put in place half-made and not reported, and the scratch directory is removed."""
    node.pin(node.first)
    failing = tmp_path / "bin" / tool  # fails for the second checkout, after the first is in place
    failing.write_text(
        "#!/bin/bash\n"
        'if [[ "$*" == *"/FlashRT-Nexus.incoming."* && ( ${0##*/} != git || " $* " == *" checkout "* ) ]]; then\n'
        "  echo 'this step fails' >&2\n"
        "  exit 76\n"
        "fi\n"
        f'exec {shutil.which(tool)} "$@"\n'
    )
    failing.chmod(0o755)
    if tool == "mktemp":  # a run that went on without its directory would give git an empty path: said, not run
        guard = tmp_path / "bin/git"
        guard.write_text(
            '#!/bin/bash\nif [[ "$1" == -C && -z "$2" ]]; then echo "git in no directory" >&2; exit 77; fi\n'
            f'exec {shutil.which("git")} "$@"\n'
        )
        guard.chmod(0o755)
    result = node.install()
    assert result.returncode != 0 and "this step fails" in result.stderr
    assert "git in no directory" not in result.stderr
    assert "FlashRT-Nexus: checked out" not in result.stdout
    assert not list(node.sources.glob("FlashRT-Nexus*"))
    assert _git(node.sources / "FlashRT", "rev-parse", "HEAD") == node.first
    failing.unlink()
    result = node.install()
    assert result.returncode == 0, result.stderr
    assert _git(node.sources / "FlashRT-Nexus", "rev-parse", "HEAD") == node.nexus


@pytest.mark.parametrize("stop", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_an_interrupted_setup_removes_its_scratch_directory(node, tmp_path, stop):
    """Ctrl-C, a terminal that closes or a job that is ended while a checkout is fetched."""
    node.pin(node.first)
    slow = tmp_path / "bin/git"  # a fetch that does not come back
    slow.write_text(
        f'#!/bin/bash\nif [[ " $* " == *" fetch "* ]]; then sleep 30; fi\nexec {shutil.which("git")} "$@"\n'
    )
    slow.chmod(0o755)
    process = subprocess.Popen(
        ["bash", "envs/flashrt/install.sh"],
        cwd=node.sources.parents[1],
        env=node.environment,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(200):
            if list(node.sources.glob("FlashRT.incoming.*")):
                break
            time.sleep(0.05)
        assert list(node.sources.glob("FlashRT.incoming.*"))
        os.killpg(process.pid, stop)
        assert process.wait(timeout=20) != 0
        for _ in range(200):  # (the part of the run that owns the directory removes it as it ends)
            if not list(node.sources.glob("FlashRT*")):
                break
            time.sleep(0.05)
        assert not list(node.sources.glob("FlashRT*"))
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)


def test_an_ignored_file_in_the_way_of_a_new_pin_is_kept(node):
    """git checkout overwrites an ignored file with a tracked one of the same name unless it is told not to."""
    node.pin(node.first)
    assert node.install().returncode == 0
    work = node.sources / "FlashRT"
    (work / ".git/info/exclude").write_text("csrc/hybrid_sm90/c.unit\n")
    (work / "csrc/hybrid_sm90/c.unit").write_text("mine")  # ignored here; a file of the commit the pin moves to
    node.pin(node.added)
    result = node.install()
    assert result.returncode != 0 and "was not moved" in result.stderr and "c.unit" in result.stderr
    assert (work / "csrc/hybrid_sm90/c.unit").read_text() == "mine"
    assert _git(work, "rev-parse", "HEAD") == node.first
    (work / "csrc/hybrid_sm90/c.unit").unlink()
    assert node.install().returncode == 0 and _git(work, "rev-parse", "HEAD") == node.added


@pytest.mark.parametrize("held", ["nothing", "a file", "a broken .git"])
def test_a_plain_directory_is_not_read_as_the_checkout_around_it(node, held):
    """The sources are inside this repository's checkout by default (.cache/flashrt), and git looks for a repository
    in the parent directories: a directory in a checkout's place that is not one would be read as this repository,
    on its branch, and left as a developer's."""
    parent = node.sources.parents[1]
    _git(parent, "init", "-q", "-b", "main")
    around = _commit(parent, {"README": "this repository"}, "the checkout around the sources")
    work = node.sources / "FlashRT"
    work.mkdir(parents=True)
    if held == "a file":
        (work / "notes").write_text("mine")
    if held == "a broken .git":
        (work / ".git").mkdir()
    node.pin(node.first)
    result = node.install()
    assert "developer's checkout" not in result.stdout
    if held == "nothing":
        assert result.returncode == 0, result.stderr
        assert _git(work, "rev-parse", "HEAD") == node.first
    else:
        assert result.returncode != 0 and "is not a checkout the setup can move" in result.stderr
        assert held != "a file" or (work / "notes").read_text() == "mine"
    assert _git(parent, "rev-parse", "HEAD") == around  # (and the repository around the sources was not moved)


def test_a_worktree_is_a_developers(node):
    node.pin(node.first)
    assert node.install().returncode == 0
    work = node.sources / "FlashRT"
    shutil.rmtree(work)
    _git(node.remotes["FlashRT"], "worktree", "add", "-q", "--detach", str(work), node.broken)
    result = node.install()
    assert "a worktree, a developer's checkout: left as it is" in result.stdout
    assert _git(work, "rev-parse", "HEAD") == node.broken


def test_a_path_the_kernel_build_cannot_take_is_said(node, tmp_path):
    node.pin(node.first)
    result = node.install(FLASHRT_SOURCES=str(tmp_path / "with space/flashrt"))
    assert result.returncode != 0 and "has a space in its path" in result.stderr
    assert not (tmp_path / "with space").exists()
