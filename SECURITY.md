# Security policy

## Supported versions

Only the latest release on the `main` branch receives fixes.

## Reporting a vulnerability

Please do not open a public issue for security problems. Use GitHub's
private vulnerability reporting instead: open the **Security** tab of this
repository and choose **Report a vulnerability**. Include the affected file,
the steps to reproduce and the impact you expect.

You can expect a first reply within seven days.

## Scope notes

* Model weights and datasets are downloaded from the Hugging Face Hub. Only
  load models you trust: `trust_remote_code` stays disabled in this project.
* Training configs are parsed with `yaml.safe_load`, so a config file cannot
  execute code.
* The Colab notebook passes the GitHub token as a one off header and never
  writes it to disk or to the clone URL.
