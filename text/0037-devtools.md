# RFC: `tvdev` — local development and build tools

* Status: implemented
* Pull request: #37
* Issues: (none yet)
* Implementation: telvax/devtools (`tvdev v0.1.0`), telvax/telvax `.tvdev.toml` + `devtools.lock`

## Summary

Add a separate `telvax/devtools` repository with a single `tvdev` command that helps contributors set up a local
toolchain, run the same checks as CI, build a binary from any branch, and switch between installed channels
(`develop`, `rc`, `stable`). It is the contributor equivalent of `tvpm`: the latter installs packages for users,
the former installs and drives the tools needed to work on Telvax itself.

## Motivation

The three-branch flow (RFC to follow, branches `develop` → `pre-release` → `main`) makes CI cheap on `develop`
(~2.5 min) and complete on `pre-release` (~19 min) and `main`. Two problems remain:

* `develop` publishes no binary, so a contributor who wants to *run* that code must compile it locally. On MSYS2
  UCRT64 that fails with `dlltool.exe: program not found`, and the installer silently falls back to building from
  the default branch instead of `develop`.
* Platform-specific test assumptions (hard-coded Unix paths, separator differences) were discovered only in the
  merge queue, after hours of CI, instead of on the contributor's machine.

Both are duplicated-knowledge problems: the local and CI environments run different commands and no tool
describes the prerequisites.

## Design

### 1. Repository and entrypoint

`telvax/devtools`, versioned independently, with one POSIX-shell entrypoint `tvdev` so it works on MSYS2 without
requiring a Rust toolchain to bootstrap. Contributors pin a devtools version in `devtools.lock` in the Telvax repo.

### 2. Commands in the first version

| Command | Purpose |
|---|---|
| `tvdev doctor` | Detect the platform (including `MINGW64_NT-*`, `MSYS_NT-*`, Cygwin), check rustup components and system tools (`dlltool`, `cmake`, `clang`), free disk and cache; print the exact fix command for anything missing. |
| `tvdev check` | Run the `develop` gate locally (`cargo fmt --all --check`, `cargo check --workspace`), the same commands CI uses. |
| `tvdev build --branch <name> --prefix <dir>` | Build `telvax`/`tvpm` with the right feature set and target, naming artifacts consistently with release assets. |
| `tvdev use dev\|rc\|stable` | Switch the active channel with shims/symlinks, so a stable and a dev binary coexist without editing `PATH` by hand. |
| `tvdev why` | Report the current branch, installed channels and versions, and the last CI status. |

Deferred: `tvdev ci --tier pre` to reproduce the full gate locally, and `tvdev cut-rc <version>` as a wrapper for
`scripts/cut-prerelease.sh`.

### 3. One manifest, used by local and CI

A `.tvdev.toml` in the Telvax repo declares, per binary and target, the Cargo features, the artifact names and the
commands of each CI tier. Both `tvdev` and the GitHub workflows read it. This removes the class of failures where
a command works locally but differs in CI.

### 4. Relationship to releases

`tvdev` does not create a new release path. It consumes the existing channels: `stable` from `releases/latest`
and `rc` from `vX.Y.Z-rc.N` tags. Cutting a tag stays with `scripts/cut-prerelease.sh` or the `Pre-release`
workflow. The stable tag is still created by the weekly `release.yml` schedule.

## Alternatives

* **Put the scripts in the Telvax repo.** Simpler, but every helper change re-runs Telvax CI and the tools cannot
  be versioned independently of the language.
* **Write `tvdev` in Telvax.** Attractive dogfooding, but it needs a working compiler to bootstrap and shell
  access for package managers; a shell script works on a fresh machine.
* **Only document the manual steps.** Cheapest, but it is exactly what produced the toolchain surprise on MSYS2.

## Non-goals

* Changing how `tvpm` installs packages or capabilities.
* Publishing pre-built `tvdev` binaries.
* Replacing the merge queue or the weekly release schedule.

## Open questions

* Should `tvdev doctor` be allowed to install packages (`pacman`, `apt`, `brew`), or only print the commands?
* Should CI call `tvdev check` from day one, or migrate the jobs one at a time?
* Is `tvdev` the right name, given `tvpm` already exists?
