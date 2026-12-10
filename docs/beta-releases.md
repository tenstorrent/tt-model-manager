# Beta releases

tt-model has two release channels, **stable** (`X.Y.Z`) and **beta**
(`X.Y.ZbN`), built from the same source. A beta is released like any other
version, from an `rc-v<version>` branch tagged at its head (see
[release-branches.md](release-branches.md)), but its branch is never merged
back: `main` always stays on the stable line.

This follows tt-cli's process. Its
[docs/beta-releases.md](https://github.com/tenstorrent/tt-cli/blob/main/docs/beta-releases.md)
has the full version, including how testers switch channels.

```mermaid
gitGraph
  commit id: "v0.2.0"
  commit id: "new feature"
  branch rc-v0.3.0b1
  commit id: "bump 0.3.0b1" tag: "v0.3.0b1"
  checkout main
  commit id: "fix"
  branch rc-v0.3.0
  commit id: "bump 0.3.0" tag: "v0.3.0"
  checkout main
  merge rc-v0.3.0
```

## Betas on the release train

tt-model-manager is the bottom of the train:
**tt-model-manager → tt-cli → tt-studio**. Betas are built against betas and
stables against stables: a tt-cli beta pins a tt-model-manager beta, and a
tt-cli stable pins a stable tt-model-manager release. tt-model-manager's beta
is cut first, then tt-cli's.

## Feature flags

Feature flags (`off`, `beta`, `stable`, as in tt-cli) come in a follow-up.
Until then, a beta carries whatever is on `main` when its branch is cut.

## Cutting a beta

1. **Pick the version.** Betas are pre-releases of the next minor: `0.3.0b1`,
   `0.3.0b2`, … while stable is `0.2.x`. Check what's taken with
   `git tag -l 'v0.3.0b*'`.
2. **Cut `rc-v0.3.0b1` from `main` and bump `__version__`** in
   `src/tt_kernel/__init__.py` to `0.3.0b1` as the branch's first commit.
3. **Test and tag** the head `v0.3.0b1`, as in
   [release-branches.md](release-branches.md).
4. **Delete the branch.** Fixes found while testing land on `main` first
   through a normal PR, then go onto the branch. Nothing is merged back.

`release.yml` creates a GitHub release marked as a pre-release, so a beta never
becomes the repo's "Latest release".

## What the workflow enforces

- **Versions.** `release.yml` accepts only `X.Y.Z` and `X.Y.ZbN`.
- **Tag origin.** A tag is released only if its commit is on the matching
  `rc-v<version>` branch or on `main`, and the tag matches `__version__`.
