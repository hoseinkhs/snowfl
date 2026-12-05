from src.apps import ReeFLClassificationApp

class SNOWFLClassificationApp(ReeFLClassificationApp):
    def __init__(self, ckp, **kwargs):
        super().__init__(ckp, **kwargs)
        args = getattr(ckp.config.app, "args", None)
        if args is not None:
            pm = getattr(args, "pruning_mode", None)
            ws = getattr(args, "width_scaling", None)
            if pm is None:
                print("[SNOWFL APP] WARNING: pruning_mode not set in config - SNIP will not activate")
            if ws is None:
                print("[SNOWFL APP] WARNING: width_scaling not set in config - defaults to [1.0]")
