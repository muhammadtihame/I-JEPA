# Security Policy

## Reporting a Vulnerability

If you discover a security issue in JEPA-Lite (for example, unsafe deserialization, path traversal, or dependency vulnerabilities), please report it privately through GitHub Security Advisories on the repository rather than opening a public issue.

## Checkpoint Safety

Full training checkpoints (`latest.pt`, `best.pt`) contain pickled Python RNG and optimizer states and are loaded with `weights_only=False`. Only load training checkpoints from trusted sources. Use `model_only.pt` for sharing weights.
