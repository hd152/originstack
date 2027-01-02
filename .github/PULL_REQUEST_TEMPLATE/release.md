### Summary

Release branch for X.Y.Z. **Do not merge before the stable release**: the website deploys from `main`.

### Release checklist

Steps and details: [Cutting a release](https://github.com/hd152/originstack/blob/main/dev-notes/maintenance.md#cutting-a-release).

**Beta** (leave out for a hotfix)
- [ ] `vX.Y.Z-beta.1` published as a pre-release
- [ ] *Sample sessions* workflow passed on this branch
- [ ] Fixes this release needs are cherry-picked from `main` (`git cherry-pick -x`)

**On this branch**
- [ ] `VERSION` is `X.Y.Z`, and `androidBuild` in `android/gradle.properties` is 0
- [ ] `CHANGELOG.md`: `[Unreleased]` becomes `[X.Y.Z] - date`, with a fresh empty `[Unreleased]` above it
- [ ] `docs/whats-new.html`: new block for the version
- [ ] `python tools/build_cli_reference.py`
- [ ] `codemeta.json`: `version`, `softwareVersion`, `dateModified`
- [ ] `python tools/build_site_i18n.py --check`
- [ ] Browser engine rebuilt: `python tools/build_web_engine.py --keep-native`, or `--wheel` with the wheel from the *browser version* workflow when the crate changed
- [ ] Check-up engine rebuilt: `python tools/build_web_engine.py --checkup`
- [ ] Full test suite and `ruff check` pass
- [ ] CI is green on the last commit

**Publish**
- [ ] Maintainer has decided to release (the tag starts public builds)
- [ ] This pull request is out of draft and merged
- [ ] `gh release create vX.Y.Z`, targeting the merge commit, or this branch's last commit when `main` has moved on
- [ ] Android APK signed and its three files uploaded by hand
- [ ] `python tools/check_release_assets.py` reports every file

**Afterwards**
- [ ] winget manifest folder for X.Y.Z
- [ ] Milestone X.Y.Z closed, and anything still open moved to the next one
