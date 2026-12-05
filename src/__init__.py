try:
    import flwr.common as _fc
    for _old, _new in (
        ("Weights", "NDArrays"),
        ("weights_to_parameters", "ndarrays_to_parameters"),
        ("parameters_to_weights", "parameters_to_ndarrays"),
    ):
        if not hasattr(_fc, _old) and hasattr(_fc, _new):
            setattr(_fc, _old, getattr(_fc, _new))
        if not hasattr(_fc, _new) and hasattr(_fc, _old):
            setattr(_fc, _new, getattr(_fc, _old))
    del _fc
except Exception:
    pass
