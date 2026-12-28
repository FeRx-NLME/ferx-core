//! Guard: `tools/linux-test.sh` builds the container layout #1688 measured, and its
//! failure messages say what actually failed.
//!
//! The script is how a contributor gets a Linux number for a fit (Linux is the reference
//! platform: macOS and Linux disagreed on fits through the OS libm until #1688). Every piece of its
//! `docker run` is there because the plain version was measured broken:
//!
//! - the tree mounted read-write at `/src` lets the `gen_*_anchor` tests overwrite the
//!   committed `nonmem_anchor/*.csv` in the host tree; mounted `:ro` there, they fail;
//! - without the git common dir mounted at its own path, every `git ls-files` test fails;
//! - above one build job, the full sweep is OOM-killed on Docker Desktop's default VM;
//! - an arch-shared target volume fails with `exec format error`, not a clean rebuild.
//! - with any step in the foreground of the container's PID-1 bash, Ctrl-C left the
//!   container running and the next run blocked on the cargo lock (#1693).
//!
//! `--dry-run` prints the command without touching docker, so these run on every PR with
//! no daemon. Tier 2: they spawn `bash` and read no numerical path.

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// A private directory for fake `docker` binaries. PID + nonce, so concurrent test
/// binaries never share a fixed path (the #1322 race).
fn scratch_dir() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(&format!("ferx-linux-test-{}-", std::process::id()))
        .tempdir()
        .expect("create a scratch dir")
}

/// An executable shell script at `dir/name`.
fn write_exe(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write fake docker");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    path
}

fn run_script(docker: &Path, args: &[&str]) -> Output {
    Command::new("bash")
        .arg(repo_root().join("tools/linux-test.sh"))
        .args(args)
        .env("FERX_DOCKER", docker)
        .current_dir(repo_root())
        .output()
        .expect("spawn bash tools/linux-test.sh")
}

/// The three parts of a `--dry-run`: the image tag and its recipe, the `docker run` argv
/// (whitespace-split) and the in-container script's lines.
struct DryRun {
    image: String,
    recipe: Vec<String>,
    argv: Vec<String>,
    inner: Vec<String>,
}

fn dry_run(args: &[&str]) -> DryRun {
    dry_run_of(&repo_root().join("tools/linux-test.sh"), args, &[])
}

fn dry_run_of(script: &Path, args: &[&str], env: &[(&str, &str)]) -> DryRun {
    let dir = scratch_dir();
    // A docker that leaves evidence if anything calls it. `/nonexistent` would also do for
    // "not called", but only by failing loudly; this one proves the negative even if a
    // regression tolerated the failure.
    let sentinel = dir.path().join("docker-was-called");
    let docker =
        write_exe(dir.path(), "docker", &format!("touch '{}'\nexit 0", sentinel.display()));
    let out = Command::new("bash")
        .arg(script)
        .args(args)
        .env("FERX_DOCKER", &docker)
        .envs(env.iter().copied())
        .current_dir(repo_root())
        .output()
        .expect("spawn bash linux-test.sh");
    assert!(
        out.status.success(),
        "--dry-run must exit 0 without docker; got {:?}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !sentinel.exists(),
        "--dry-run invoked the docker binary — it must print the command and touch nothing"
    );
    let stdout = String::from_utf8(out.stdout).expect("utf-8 stdout");
    let mut lines = stdout.lines();
    let image = lines
        .next()
        .and_then(|l| l.strip_prefix("# image "))
        .and_then(|l| l.strip_suffix(", built on first use from:"))
        .unwrap_or_else(|| panic!("dry-run layout:\n{stdout}"))
        .to_string();
    let recipe =
        lines.by_ref().take_while(|l| *l != "# docker command:").map(str::to_string).collect();
    let argv = lines
        .next()
        .expect("the docker argv line")
        .split_whitespace()
        .map(str::to_string)
        .collect();
    assert_eq!(lines.next(), Some("# inner script ($inner):"), "dry-run layout:\n{stdout}");
    DryRun { image, recipe, argv, inner: lines.map(str::to_string).collect() }
}

impl DryRun {
    /// Every value passed with `flag` (`-v`, `-e`, `--platform`).
    fn values(&self, flag: &str) -> Vec<&str> {
        self.argv.windows(2).filter(|w| w[0] == flag).map(|w| w[1].as_str()).collect()
    }

    fn inner_line(&self, pred: impl Fn(&str) -> bool) -> Option<usize> {
        self.inner.iter().position(|l| pred(l))
    }

    /// The name of the volume mounted at `dest`.
    fn volume_at(&self, dest: &str) -> String {
        let suffix = format!(":{dest}");
        let v = self.values("-v");
        v.iter()
            .find_map(|m| m.strip_suffix(suffix.as_str()))
            .unwrap_or_else(|| panic!("no volume mounted at {dest}: {v:?}"))
            .to_string()
    }
}

#[test]
fn dry_run_prints_the_measured_container_layout() {
    let d = dry_run(&["--dry-run", "--", "test", "--test", "foo"]);
    let mounts = d.values("-v");
    let envs = d.values("-e");

    // The tree is read-only at /ro, and nothing of the host is writable at /src.
    assert!(
        mounts.iter().any(|m| m.ends_with(":/ro:ro")),
        "the tree must be mounted READ-ONLY at /ro (a writable mount lets gen_*_anchor \
         rewrite committed fixtures in the host tree): {mounts:?}"
    );
    assert!(
        !mounts.iter().any(|m| m.contains(":/src")),
        "nothing may be mounted at /src — it must be a copy, or the gen_*_anchor writes \
         reach the host tree: {mounts:?}"
    );

    // The copy-in excludes the build dir and the git dir.
    let tar = d
        .inner_line(|l| l.starts_with("tar -C /ro"))
        .map(|i| d.inner[i].clone())
        .expect("the inner script copies /ro with tar");
    assert!(
        tar.contains("--exclude=./target") && tar.contains("--exclude=./.git "),
        "the copy must exclude target/ and .git: {tar}"
    );

    // The git common dir, read-only, at its own absolute path.
    let git_mount = mounts.iter().find(|m| {
        let parts: Vec<&str> = m.split(':').collect();
        parts.len() == 3 && parts[0] == parts[1] && parts[0].ends_with(".git")
    });
    assert!(
        git_mount.is_some_and(|m| m.ends_with(":ro")),
        "the git common dir must be mounted read-only at its own absolute path, or every \
         `git ls-files` test fails in the container: {mounts:?}"
    );

    assert!(
        envs.contains(&"RAYON_NUM_THREADS=1"),
        "RAYON_NUM_THREADS=1 must be set, as ci.yml / slow-tests.yml set it: {envs:?}"
    );
    assert!(
        envs.contains(&"CARGO_BUILD_JOBS=1"),
        "CARGO_BUILD_JOBS must default to 1 (2 is OOM-killed on the default 8 GB VM): {envs:?}"
    );
    assert!(
        envs.contains(&"CARGO_TARGET_DIR=/target"),
        "CARGO_TARGET_DIR must point at the /target volume, or every run is a cold build in \
         the throwaway /src/target: {envs:?}"
    );

    // Marker first, then cargo with the passthrough args.
    let marker = d
        .inner_line(|l| l.starts_with("echo \"ferx-platform: Linux/"))
        .expect("the inner script must echo the `ferx-platform: Linux/` marker");
    let cargo = d.inner_line(|l| l.starts_with("cargo ")).expect("the inner script must run cargo");
    assert!(
        marker < cargo,
        "the platform marker must be printed before cargo runs:\n{}",
        d.inner.join("\n")
    );
    assert!(
        d.inner[cargo].starts_with("cargo test --test foo "),
        "the args after `--` must be passed to cargo, in order, right after `cargo`: {}",
        d.inner[cargo]
    );

    // The script's exit status is cargo's: a red Linux run must not report success. The
    // workload subshell exits with it, and PID 1 ends on `wait $!`, whose status is the
    // subshell's.
    let n = d.inner.len();
    assert!(
        d.inner.get(cargo + 1).map(String::as_str) == Some("code=$?")
            && d.inner[n - 3] == "exit \"$code\""
            && d.inner[n - 2] == ") &"
            && d.inner[n - 1] == "wait $!",
        "the inner script must capture cargo's status on the next line, exit the workload \
         subshell with it, and end on `wait $!`:\n{}",
        d.inner.join("\n")
    );

    // Ctrl-C stops the container (#1693), in EVERY phase. bash is PID 1, so a signal it has
    // no handler for is dropped, and a trap only runs once a FOREGROUND child exits: the
    // whole workload (copy, free-space check, `rustup toolchain install`, cargo) must
    // run in one background subshell, under INT and TERM traps set before it, that kill
    // every other process in the container. Measured: without them the container was still
    // Up 10 s after SIGINT; with them Ctrl-C during the copy, the toolchain install and
    // cargo each exits 130 within 2 s, and the next run does not block on the cargo lock.
    let stop = d
        .inner_line(|l| l.starts_with("stop() {"))
        .expect("the inner script defines the stop() trap handler");
    assert!(
        d.inner[stop].contains("kill -TERM -1") && d.inner[stop].contains("exit \"$1\""),
        "stop() must signal every process in the container and exit with its argument: {}",
        d.inner[stop]
    );
    let open = d.inner_line(|l| l == "(").expect("the workload runs in a `(` … `) &` subshell");
    let copy = d.inner_line(|l| l.starts_with("tar -C /ro")).expect("the copy-in");
    let rustup =
        d.inner_line(|l| l.starts_with("rustup toolchain install")).expect("the toolchain install");
    assert!(
        open < copy && copy < rustup && rustup < marker && marker < cargo && cargo < n - 2,
        "the copy, the toolchain install, the marker and cargo must all sit inside the background \
         subshell, or Ctrl-C is lost while that step runs:\n{}",
        d.inner.join("\n")
    );
    for (sig, code) in [("INT", 130), ("TERM", 143)] {
        let trap = format!("trap 'stop {code}' {sig}");
        let at = d.inner_line(|l| l == trap).unwrap_or_else(|| {
            panic!("the inner script must carry `{trap}`:\n{}", d.inner.join("\n"))
        });
        assert!(
            stop < at && at < open,
            "`{trap}` must be set after stop() and before the workload starts"
        );
    }

    // `set -e` is off around cargo, or a failing cargo exits the script before the OOM
    // hint below can ever print.
    assert!(
        d.inner[marker..cargo].iter().any(|l| l == "set +e"),
        "`set +e` must sit between the marker and cargo, or the OOM hint is unreachable:\n{}",
        d.inner.join("\n")
    );

    // An OOM-killed process (6.9 GB peak on an 8 GB VM at -j1) gets the hint that blames
    // the VM, not the test — and only when cargo failed with a SIGKILL in its stderr.
    let hint = d
        .inner_line(|l| {
            l.contains("SIGKILLed (likely out of memory) — lower --jobs or raise Docker")
        })
        .expect("the inner script must carry the OOM hint");
    assert!(
        hint > cargo
            && d.inner[hint - 1].contains("\"$code\" -ne 0")
            && d.inner[hint - 1].contains("grep -q 'SIGKILL'"),
        "the OOM hint must be gated on a failed cargo whose stderr shows SIGKILL:\n{}",
        d.inner.join("\n")
    );

    // --jobs N overrides the default, and only it.
    let d3 = dry_run(&["--dry-run", "--jobs", "3", "--", "test"]);
    let envs3 = d3.values("-e");
    assert!(
        envs3.contains(&"CARGO_BUILD_JOBS=3") && !envs3.contains(&"CARGO_BUILD_JOBS=1"),
        "--jobs 3 must set CARGO_BUILD_JOBS=3: {envs3:?}"
    );
}

#[test]
fn amd64_switches_platform_and_volumes_together() {
    // Both sides in one test: a flag stuck on either branch reddens it.
    let native = dry_run(&["--dry-run", "--", "test"]);
    let amd = dry_run(&["--amd64", "--dry-run", "--", "test"]);

    assert!(
        native.values("--platform").is_empty(),
        "without --amd64 no --platform may be passed (native arch): {:?}",
        native.argv
    );
    assert_eq!(
        amd.values("--platform"),
        vec!["linux/amd64"],
        "--amd64 must pass --platform linux/amd64"
    );

    // Every cache and the image tag switch together: a cross-arch target dir fails with
    // `exec format error`, not a rebuild, and one local tag holds one platform.
    for dest in ["/target", "/usr/local/cargo/registry", "/usr/local/rustup"] {
        let (n, a) = (native.volume_at(dest), amd.volume_at(dest));
        assert!(
            !n.ends_with("-amd64") && a == format!("{n}-amd64"),
            "--amd64 must use the native volume's -amd64 twin at {dest}: {n} vs {a}"
        );
    }
    assert!(
        !native.image.ends_with("-amd64") && amd.image == format!("{}-amd64", native.image),
        "--amd64 must tag its own image: {} vs {}",
        native.image,
        amd.image
    );
    assert!(
        native.argv.contains(&native.image) && amd.argv.contains(&amd.image),
        "docker run must use the image the dry-run names"
    );
}

#[test]
fn image_carries_cmake_so_runs_need_no_apt() {
    let d = dry_run(&["--dry-run", "--", "test"]);
    assert!(
        d.image.starts_with("ferx-linux-test:"),
        "the run image is the derived one, not bare rust:1: {}",
        d.image
    );
    assert_eq!(d.recipe.first().map(String::as_str), Some("FROM rust:1"), "{:?}", d.recipe);
    assert!(
        d.recipe.iter().any(|l| l.contains("apt-get install") && l.contains("cmake")),
        "the image recipe must install cmake (nlopt needs it): {:?}",
        d.recipe
    );
    assert!(
        !d.inner.iter().any(|l| l.contains("apt-get")),
        "the per-run script must not apt-install anything (#1694: offline runs exit 2):\n{}",
        d.inner.join("\n")
    );
}

#[test]
fn toolchain_is_installed_explicitly_into_a_rustup_volume() {
    let d = dry_run(&["--dry-run", "--", "test"]);
    assert_eq!(d.volume_at("/usr/local/rustup"), "ferx-linux-rustup");

    let install = d.inner_line(|l| l.starts_with("rustup toolchain install")).expect(
        "the inner script must run `rustup toolchain install` (auto-install is deprecated)",
    );
    let cd = d.inner_line(|l| l == "cd /src").expect("cd /src");
    let marker = d.inner_line(|l| l.starts_with("echo \"ferx-platform:")).expect("marker");
    assert!(
        cd < install && install < marker,
        "install must run inside /src (where rust-toolchain.toml is) and before the marker \
         reads `rustc -V`:\n{}",
        d.inner.join("\n")
    );
    // No argument: the channel comes from rust-toolchain.toml, never from this script.
    assert!(
        d.inner[install].trim_end_matches(['\\', ' ']).ends_with("2>&1")
            && !d.inner[install].contains("stable"),
        "`rustup toolchain install` takes no toolchain argument: {}",
        d.inner[install]
    );
    // Offline, a failed install warns and carries on with the volume's toolchain.
    let fallback = &d.inner[install + 1];
    assert!(
        fallback.trim_start().starts_with("|| echo")
            && fallback.contains("offline")
            && !fallback.contains("exit"),
        "a failed install must warn, not abort: {fallback}"
    );
}

/// A throwaway git repo holding a copy of the script, so the script sees another tree.
fn script_in_other_tree(dir: &Path) -> PathBuf {
    let ok = Command::new("git").args(["init", "-q"]).arg(dir).status().expect("git init");
    assert!(ok.success(), "git init failed");
    std::fs::create_dir(dir.join("tools")).expect("mkdir tools");
    let script = dir.join("tools/linux-test.sh");
    std::fs::copy(repo_root().join("tools/linux-test.sh"), &script).expect("copy script");
    script
}

#[test]
fn each_worktree_gets_its_own_target_volume() {
    let here = dry_run(&["--dry-run", "--", "test"]).volume_at("/target");
    let again = dry_run(&["--dry-run", "--", "test"]).volume_at("/target");
    let dir = scratch_dir();
    let other = dry_run_of(&script_in_other_tree(dir.path()), &["--dry-run", "--", "test"], &[]);
    let there = other.volume_at("/target");

    let hash = here.strip_prefix("ferx-linux-target-").unwrap_or_else(|| panic!("{here}"));
    assert!(
        hash.len() == 12 && hash.chars().all(|c| c.is_ascii_hexdigit()),
        "target volume is ferx-linux-target-<12 hex>: {here}"
    );
    assert_eq!(here, again, "the same tree must reuse its volume, or every run is cold");
    assert_ne!(
        here, there,
        "two trees must not share a target volume: one links against the other's \
         artifacts and reports its tests (#1694)"
    );
    // The caches that are safe to share stay shared.
    for dest in ["/usr/local/cargo/registry", "/usr/local/rustup"] {
        assert_eq!(
            dry_run(&["--dry-run", "--", "test"]).volume_at(dest),
            other.volume_at(dest),
            "{dest} is shared across trees"
        );
    }
}

#[test]
fn cold_build_checks_free_space_first() {
    let d = dry_run(&["--dry-run", "--", "test"]);
    let gate = d
        .inner_line(|l| l.contains("-z \"$(ls -A /target)\""))
        .expect("the free-space check is gated on an empty target volume");
    assert!(
        d.inner[gate].starts_with("if [ 30 -gt 0 ]"),
        "default threshold is 30 GB (a cold build takes ~25): {}",
        d.inner[gate]
    );
    let refuse = d
        .inner_line(|l| l.contains("cold build into an empty target volume"))
        .expect("the refusal message");
    assert!(
        d.inner[refuse - 1].contains("-lt 30") && d.inner[refuse + 1].trim() == "exit 2",
        "below the threshold the run must refuse with exit 2:\n{}",
        d.inner.join("\n")
    );
    let cargo = d.inner_line(|l| l.starts_with("cargo ")).expect("cargo");
    assert!(gate < cargo, "the check must run before cargo");

    let off = dry_run_of(
        &repo_root().join("tools/linux-test.sh"),
        &["--dry-run", "--", "test"],
        &[("FERX_LINUX_MIN_FREE_GB", "0")],
    );
    assert!(
        off.inner.iter().any(|l| l.starts_with("if [ 0 -gt 0 ]")),
        "FERX_LINUX_MIN_FREE_GB=0 must disable the check:\n{}",
        off.inner.join("\n")
    );

    let dir = scratch_dir();
    let docker = write_exe(dir.path(), "docker", "exit 0");
    let out = Command::new("bash")
        .arg(repo_root().join("tools/linux-test.sh"))
        .args(["--dry-run", "--", "test"])
        .env("FERX_DOCKER", &docker)
        .env("FERX_LINUX_MIN_FREE_GB", "lots")
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(2), "a non-numeric threshold is a usage error");
}

#[test]
fn image_is_built_only_when_missing() {
    let dir = scratch_dir();
    let log = dir.path().join("calls");
    let marker = dir.path().join("image-present");
    // Logs each subcommand; `image inspect` succeeds only once the marker exists.
    let docker = write_exe(
        dir.path(),
        "docker",
        &format!(
            "echo \"$1\" >> '{log}'\n\
             case \"$1\" in\n\
               image) [ -e '{marker}' ] ;;\n\
               build) cat > /dev/null; exit 0 ;;\n\
               *) exit 0 ;;\n\
             esac",
            log = log.display(),
            marker = marker.display()
        ),
    );
    let calls = || {
        let c = std::fs::read_to_string(&log).expect("read call log");
        std::fs::remove_file(&log).expect("reset call log");
        c.lines().map(str::to_string).collect::<Vec<_>>()
    };

    let out = run_script(&docker, &["--", "test"]);
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(calls(), ["info", "image", "build", "run"], "missing image: build, then run");

    std::fs::write(&marker, "").expect("mark image present");
    let out = run_script(&docker, &["--", "test"]);
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(calls(), ["info", "image", "run"], "present image: no rebuild");
}

#[test]
fn missing_docker_and_dead_daemon_are_told_apart() {
    let dir = scratch_dir();

    // No binary at all.
    let out = run_script(Path::new("/nonexistent/docker"), &["--", "test"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "no docker binary: exit 2; stderr: {err}");
    assert!(
        err.contains("docker not found") && !err.contains("daemon"),
        "no docker binary must say `docker not found` and give no daemon advice: {err}"
    );

    // A binary whose `info` fails: the daemon is down.
    let docker = write_exe(dir.path(), "docker", "exit 1");
    let out = run_script(&docker, &["--", "test"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "daemon down: exit 2; stderr: {err}");
    assert!(
        err.contains("docker daemon not reachable (docker info failed)")
            && err.contains("start the Docker daemon and retry")
            && !err.to_lowercase().contains("install"),
        "a present binary with a dead daemon must name the daemon, not suggest installing \
         docker: {err}"
    );
}
