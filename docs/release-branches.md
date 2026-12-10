# Release branches

Every tt-model release, stable or beta, ships from a short-lived `rc-v<version>`
branch cut from `main`. Stabilization happens there, the release is tagged at
the branch's head, and a stable branch is then merged back into `main`. Beta
branches follow [beta-releases.md](beta-releases.md) and are never merged
back. `main` stays open for feature work throughout.

This is the same process tt-cli uses. Its
[docs/release-branches.md](https://github.com/tenstorrent/tt-cli/blob/main/docs/release-branches.md)
has the full version.

```mermaid
gitGraph
  commit id: "v0.1.0"
  commit id: "feature A"
  branch rc-v0.2.0
  commit id: "hot fix"
  commit id: "bump 0.2.0" tag: "v0.2.0"
  checkout main
  commit id: "feature B"
  merge rc-v0.2.0
```

| Release | Branch        | Tag        |
| ------- | ------------- | ---------- |
| Stable  | `rc-v0.2.0`   | `v0.2.0`   |
| Patch   | `rc-v0.2.1`   | `v0.2.1`   |
| Beta    | `rc-v0.3.0b1` | `v0.3.0b1` |

## The release train

tt-model-manager is the bottom of the release train:
**tt-model-manager → tt-cli → tt-studio**. On each train it is released first,
then tt-cli, then tt-studio. A tt-cli beta pins a tt-model-manager beta, and a
tt-cli stable release pins a stable tt-model-manager release, so cut this
repo's release before asking tt-cli to cut theirs.

## 1. Cut the branch

```console
git checkout -b rc-v0.2.0 main
git push origin rc-v0.2.0
```

## 2. Test it without releasing anything

Trigger `release.yml` manually (Actions tab → "release" → "Run workflow",
selecting `rc-v0.2.0`). It builds the sdist and wheel, smoke-tests the
installed wheel, and runs the offline test suite, but releases nothing without
a `refs/tags/v*` ref. Testers can install the wheel from that run's `dist`
artifact.

## 3. Hot fixes go directly on the branch

Fix bugs found in testing with a PR targeting `rc-v0.2.0`. There is no
cherry-pick: the fixes reach `main` when the branch merges back (step 6).
On a beta branch it's the other way round: fix on `main` first, then
cherry-pick onto the branch.

## 4. Bump the version

On the branch, set `__version__` in `src/tt_kernel/__init__.py` to the release
(`0.2.0`). It is the only place the version lives: `pyproject.toml` reads it.
Merge that through a PR into the branch. A beta branch bumps to `0.3.0b1` as
its first commit instead, right after it is cut.

## 5. Tag the head

```console
git checkout rc-v0.2.0 && git pull
git tag v0.2.0
git push origin v0.2.0
```

This triggers `release.yml`: build → test suite → GitHub release with the
sdist and wheel attached. The workflow accepts a tag only on its own
`rc-v<version>` branch (or `main`) and only if it matches `__version__`.
Publishing to a package index is not set up yet.

## 6. Merge back and delete the branch

Open a PR from `rc-v0.2.0` into `main` to bring the hot fixes and version bump
over, then delete the branch. The published tag stays.

A beta branch is only deleted: its fixes already landed on `main` first, and
its version must not reach `main`.
