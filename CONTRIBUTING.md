# Contributing

Thanks for your interest in R3LM!

## Getting Started

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Install dev dependencies: `pip install -e ".[dev]"`
4. Make your changes
5. Run linting: `ruff check src/ scripts/`
6. Submit a pull request

## Adding a New Domain

1. Create a new constitution YAML in `configs/constitutions/`
2. Collect domain-specific prompts in `data/<domain>/train.jsonl`
3. Generate candidates, label them, and train a judge — the pipeline is domain-agnostic

## Reporting Issues

Open an issue with:
- What you expected
- What happened
- Steps to reproduce

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
