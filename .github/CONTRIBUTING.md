# Contributing

Contributions to Huge Menace's extensions are welcome: bug reports, fixes, features and documentation. This guide covers how to get set up and what a pull request needs.

## Before You Start

- Search the existing issues first. Report a new bug or request a feature through the issue templates.
- Open an issue to discuss anything large before starting on it, so the work fits the project's direction.
- Report a security problem privately, as [SECURITY.md](SECURITY.md) describes, never in a public issue.

## Setting Up

You need Python 3.14 and git, on Linux, macOS or Windows. A repository with a native module also needs rustup. Below, `python` stands for Python 3.14: `python3.14` on Linux and macOS, `py -3.14` on Windows.

```
git clone --recursive https://github.com/hugemenace/<repository>.git
cd <repository>
python tooling/bootstrap.py
python tooling/bootstrap.py --hook
```

- `--recursive` checks out the `tooling/` submodule, and `common/` in an extension. Without them nothing runs.
- `bootstrap.py` creates `.venv` with the development dependencies. Then `--hook` installs git hooks that check the formatting of the staged files and the commit message before each commit.
- The smoke test and the Blender tests find Blender through the `BLENDER_MIN` and `BLENDER_LATEST` environment variables. `python tooling/install_blender.py --into <folder>` downloads Blender 4.5.0 and the latest release for your system, checks each against its pinned digest, and prints both variables to set.
- A repository with a native module also needs cargo-audit and cargo-about. `python tooling/install_cargo_tools.py --into <folder>` downloads both and prints the folders to add to `PATH`. If one has no build for your system, it prints the `cargo install` command that builds it instead.
- A repository whose `ext.toml` pins `slangc` needs that version: `python tooling/install_slangc.py --into <folder>` downloads it and prints the folder to add to `PATH`.
- In `ext_tooling` itself the scripts are at the repository root, so the commands leave out `tooling/`.

## Making a Change

1. Read the repository's `AGENTS.md` for how it fits together, and [the shared conventions](https://github.com/hugemenace/ext_tooling/blob/main/agents/conventions.md) for the style, naming and commit rules. Both apply to people and coding agents alike.
2. Keep each pull request to one change, and keep the diff to what that change needs.
3. Run `python tooling/check.py`. CI runs the same checks on every pull request.
4. Title the pull request as a conventional commit, such as `fix: keep the selection after undo`. A `feat` or `fix` title becomes a line in the user-facing changelog, so write it for users.

Pull requests are squash merged, with the pull request title as the commit message.

## License

Each repository is licensed under the GNU General Public License, version 3 or later. By contributing, you agree that your contribution is licensed under the same terms.
