# winget manifest

The files under `manifests/` are the [winget](https://learn.microsoft.com/windows/package-manager/)
listing for OriginStack, in the folder layout that
[microsoft/winget-pkgs](https://github.com/microsoft/winget-pkgs) expects. Once they are merged
there, Windows users can install the app with:

```powershell
winget install OriginStack.OriginStack
```

## Submitting a version

1. Copy `manifests/o/OriginStack/OriginStack/<version>/` into a fork of microsoft/winget-pkgs at
   the same path, and open one pull request for that one version. Microsoft's validation pipeline
   installs the package on a test machine and reports on the pull request.
2. Optionally check the files first on Windows: `winget validate --manifest <folder>`, then
   `winget install --manifest <folder>` in a sandbox.

## Updating for a new release

Each release needs a new version folder with the new `PackageVersion`, `InstallerUrl`,
`InstallerSha256` and `ReleaseDate`. The SHA-256 is that of `OriginStack-<version>-setup.exe`
from the release page. On Windows, `wingetcreate update OriginStack.OriginStack --version
<version> --urls <setup.exe URL>` writes the new folder and can open the pull request itself.

The installer is the per-user Inno Setup build (`packaging/originstack.iss`), so the manifest uses
`Scope: user` and the Inno `ProductCode` `{4D3DE3BB-8C04-4520-A51B-EAAE8DCC0FD8}_is1`.
