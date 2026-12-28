# Contributing

It is important that development velocity is maintained regardless of project complexity. Unit tests for all contributions are expected, especially for platform-specific behaviours!

## Setup

Install [lefthook](https://github.com/evilmartians/lefthook) and activate the pre-commit and pre-push hooks:

```sh
# macOS / Homebrew
brew install lefthook

# Linux (Homebrew on Linux)
brew install lefthook

# via cargo
cargo install lefthook

# then install the hooks
lefthook install
```

The pre-commit hook formats the code, applies the fixes of `cargo clippy`, and fails if
that changed a file. The pre-push hook checks both again and runs `just test`.

## Checking size

`just size` builds the library under every unique feature combination and prints
the compiled footprint of each, plus the published-crate size. It also enforces
that the C++ FFI **compiles away cleanly**: every pure-Rust combo must
link zero native code and pull neither `cc` nor `pkg-config` into its build
graph. A violation exits non-zero. The same check runs weekly (and on any PR that
touches `Cargo.toml`, `build.rs`, `third_party/`, or the script) via the `Size`
workflow, which posts the size table to the run summary.

## Mutation testing

The metric test suites are validated for *completeness* with
[`cargo-mutants`](https://github.com/sourcefrog/cargo-mutants): it compiles many
deliberately broken copies of a metric and checks the suite rejects each one. A
surviving (`MISSED`) mutant is a hole — a line the tests do not actually pin. The
bar is **zero survivors**, except the genuinely equivalent mutants documented
with their justification in `.cargo/mutants.toml`.

```sh
cargo install cargo-mutants   # once
just mutants                  # the image model, PSNR, SSIM, DSSIM
just mutants-sweep            # the remaining metrics (slow: rebuilds vendored C/C++)
```

Features are scoped per metric so each run rebuilds only what its metric needs.
`cargo-mutants` is a developer tool, run on demand rather than in CI, and is not a crate
dependency, so it has no effect on the published crate.

## Releasing

Releases are automated with [release-plz](https://release-plz.dev) and driven by
[Conventional Commits](https://www.conventionalcommits.org): the commit messages
landed on `master` decide the next version number and fill in `CHANGELOG.md`.

### How release-plz picks the next version

release-plz scans every commit landed since the last release tag, maps each to a
bump from its Conventional Commit type, and applies the **largest** bump any one
of them implies. The version in the open release PR therefore reflects everything
accumulated on `master` since the last release, and rises as more commits land.

A breaking change bumps the major version, as in standard SemVer:

| Highest-ranked commit on `master`           | Bump                        |
| ------------------------------------------- | --------------------------- |
| `feat!:` / `fix!:` / any `BREAKING CHANGE:` | major (`1.2.0 → 2.0.0`)     |
| `feat:`                                     | minor (`1.2.0 → 1.3.0`)     |
| `fix:`                                      | patch (`1.2.0 → 1.2.1`)     |
| `docs:`, `chore:`, `test:`, `refactor:`, …  | patch (`1.2.0 → 1.2.1`)     |

To cut a release:

1. Land changes on `master` with Conventional Commit messages (`feat:`, `fix:`,
   `refactor!:`, ...).
2. release-plz maintains an open **release PR** that bumps the version in
   `Cargo.toml`, updates `CHANGELOG.md`, and refreshes `Cargo.lock`. Review it as
   you would any other PR.
3. If `Human audits` fails on the release PR, audited code changed since it was last
   signed. A person listed in `.countersign/signers` runs `just countersign` on an
   up-to-date `master`, and signs each waiting file after reading it, or waives it. This
   needs [mise](https://mise.jdx.dev), on Linux. Commit `.countersign/` and land it on
   `master`, not on the branch of the release PR: release-plz maintains that branch
   itself, and updates it after the push to `master`. `just check-audits` lists what is
   still waiting.
4. **Merge the release PR.** The release workflow then runs the full CI suite on
   the merged commit, including `Human audits`, and builds the [`iqa-cli` archives](README.md#prebuilt-binaries).
   Once all of that succeeds, release-plz publishes both crates to crates.io, and
   gives each a git tag (`iqa-vX.Y.Z` and `iqa-cli-vX.Y.Z`) and a GitHub release.
5. The workflow signs a build provenance attestation for the archives and attaches
   them to the `iqa-cli` release.

If any CI job or archive fails, is cancelled, or never gets a runner, the release job is
skipped and nothing is published. To recover, re-run the failed jobs of that
Release-plz workflow run, or land a fix on `master`: every push there runs the
workflow again, and it publishes any version that is not yet on crates.io.

The release PR can be squashed or merged with a merge commit. After a merge commit,
release-plz publishes and tags the last commit of the PR, while the archives are built
from the merge commit. If the two do not have the same files, because `master` had changes
that the PR lacked, `Plan binaries` fails and nothing is published. A re-run
fails too: land another change on `master`, and the version is published from there.

If attaching the archives fails, the crates are already published. Re-run the failed jobs:
that uploads the same archives again. Re-running all jobs works too, and builds them anew.
A release that already has its `SHA256SUMS` is never changed. Do this in the run that
published the release (after a merge commit, the run of the merge commit), because later
pushes do not touch a release made from an earlier commit.

If `iqa-cli` is on crates.io but has no tag or GitHub release, release-plz does not create them
any more, and `Attach binaries` fails after every later push. Create them at the commit
that the crate was published from, which the crate itself names, and not at the latest one. Then
re-run the failed jobs of the run that published it, which GitHub allows for 30 days. That
is the run of the commit that merged the PR, and not always of the published commit:

```sh
version=2.0.0
commit=$(curl -sSf "https://static.crates.io/crates/iqa-cli/iqa-cli-$version.crate" |
  tar -xzO "iqa-cli-$version/.cargo_vcs_info.json" | jq -r .git.sha1)
gh release create "iqa-cli-v$version" --target "$commit" --title "iqa-cli-v$version" --notes ""
merge=$(gh api "repos/visualcommons/iqa-rs/commits/$commit/pulls" --jq '.[0].merge_commit_sha // empty')
gh run list --workflow release-plz.yml --commit "${merge:-$commit}"    # prints the ID of the run
gh run rerun RUN_ID --failed
```

The [`Release binaries`](.github/workflows/release-binaries.yml) workflow builds and runs all
five archives on pull requests that change how they are built. It publishes nothing.

Publishing authenticates with crates.io
[trusted publishing](https://crates.io/docs/trusted-publishing) over OIDC, so no
registry token is stored in the repository. The workflow lives in
[`.github/workflows/release-plz.yml`](.github/workflows/release-plz.yml).
