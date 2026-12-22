# Contribution guidelines

First off, thank you for considering contributing to `{{cookiecutter.project_slug}}`.

If your contribution is not straightforward, please first discuss the change you
wish to make by creating a new issue before making the change.

## Reporting issues

Before reporting an issue on the
[issue tracker](https://github.com/{{cookiecutter.__gh_slug}}/issues),
please check that it has not already been reported by searching for some related
keywords.

## Pull requests

Try to do one pull request per change.

### Updating the changelog

Update the changes you have made in
[CHANGELOG](CHANGELOG.md)
file under the **Unreleased** section.

Add the changes of your pull request to one of the following subsections,
depending on the types of changes defined by
[Keep a changelog](https://keepachangelog.com/en/1.0.0/):

- `Added` for new features.
- `Changed` for changes in existing functionality.
- `Deprecated` for soon-to-be removed features.
- `Removed` for now removed features.
- `Fixed` for any bug fixes.
- `Security` in case of vulnerabilities.

If the required subsection does not exist yet under **Unreleased**, create it!

## Developing

### Set up

This is no different from other TypeScript projects.

```shell
git clone https://github.com/{{cookiecutter.__gh_slug}}
cd {{cookiecutter.project_slug}}
make test
```

### Useful Commands

- `make init`: install dependencies and Git hooks when `prek` is available
- `make test`: run the test suite
- `make build`: build the project
