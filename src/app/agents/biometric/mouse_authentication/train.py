from __future__ import annotations

from argparse import ArgumentParser
from typing import Sequence

from app.agents.biometric.mouse_authentication.bilstm_cnn_train import (
    main as bilstm_cnn_main,
)
from app.agents.biometric.mouse_authentication.siamese_tcn_train import (
    main as siamese_tcn_main,
)


def main(argv: Sequence[str] | None = None) -> int:
    """Backward-compatible dispatcher for model-specific training CLIs.

    Use model-specific files directly for explicit architecture selection:
    * ``bilstm_cnn_train.py``
    * ``siamese_tcn_train.py``

    This dispatcher keeps existing commands working by reading ``--model-type``
    and forwarding all remaining arguments unchanged.
    """
    parser = ArgumentParser(add_help=False)
    parser.add_argument(
        "--model-type",
        choices=["bilstm_cnn", "siamese_tcn"],
        default="bilstm_cnn",
    )
    args, remaining = parser.parse_known_args(argv)

    if args.model_type == "siamese_tcn":
        return siamese_tcn_main(remaining)
    return bilstm_cnn_main(remaining)


if __name__ == "__main__":
    raise SystemExit(main())
