def main(*args, **kwargs):
    from app.agents.federated_learning.biometric.fl_trainer import main as _main

    return _main(*args, **kwargs)


__all__ = ["main"]
